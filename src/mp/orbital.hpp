#ifndef AUTOQC_MP_ORBITAL_HPP
#define AUTOQC_MP_ORBITAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "mp/mp.hpp"
#include "scf/soscf.hpp"
#include "utils/cast.hpp"
#include "utils/linear_solver.hpp"
#include "utils/newton.hpp"
#include "utils/symmetry.hpp"
#include "wick/oo.hpp"
#include "wick/orbital.hpp"

namespace autoqc {

enum class MP2Functional : std::uint8_t { kRS, kHylleraas };

// Local resident MP2 at current physical fields: RS includes singles;
// Hylleraas uses only doubles and its explicit variational functional.
// Borrows the physical workspace; both objects are synchronous/nonreentrant.
// Unknowns are independent pair/joint/dense coordinates. Generated full-index
// E/R use explicit, preparation-allocated lowering buffers (not packed
// kernels). Neither the existing canonical MP2 driver nor its result layout is
// changed.
template <class Reference, MP2Functional functional = MP2Functional::kRS>
class MP2OrbitalWorkspace {
 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  using Physical = CorrelatedOrbitalWorkspace<Reference>;
  using Spec = std::conditional_t<functional == MP2Functional::kRS, MPSpec<2>,
                                  HylleraasMP2Spec>;
  static constexpr std::size_t kPerturbationOrder = 2;
  static constexpr auto kFunctional = functional;
  static_assert(functional == MP2Functional::kRS ||
                functional == MP2Functional::kHylleraas);
  static constexpr std::size_t kChannels = Physical::kFockChannels;
  static constexpr std::size_t kSinglesBlocks =
      functional == MP2Functional::kRS ? kChannels : 0;
  static constexpr std::size_t kBlocks =
      kSinglesBlocks + (kChannels == 2 ? 3 : 1);
  using Columns = std::array<std::span<const std::size_t>, kChannels>;

  explicit MP2OrbitalWorkspace(CorrelatedOrbitalWorkspace<Reference>& physical,
                               std::size_t frozen_core = 0,
                               const EinsumExecutionPolicy& execution = {})
      : physical_(physical),
        phase_(physical.ReferenceState().SCF().Molecule().GetAllocator(),
               physical.ReferenceState()
                   .SCF()
                   .Molecule()
                   .ResourceOwner()
                   ->AvailableBytes()),
        execution_(execution) {
    InitializeColumns();
    const auto& scf = physical_.ReferenceState().SCF();
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      const auto sizes = SelectRohfMPColumns(
          scf.Occupations(0), scf.Occupations(1), frozen_core, columns_.Span());
      for (std::size_t s = 0; s < kChannels; ++s) {
        occupied_[s] = columns_.Span().subspan(s * rank_, sizes[s].first);
        virtuals_[s] = columns_.Span().subspan(s * rank_ + sizes[s].first,
                                               sizes[s].second);
      }
    } else {
      for (std::size_t s = 0; s < kChannels; ++s) {
        const auto storage = columns_.Span().subspan(s * rank_, rank_);
        const auto [no, nv] =
            SelectCorrelatedColumns(scf.Occupations(s), frozen_core, storage,
                                    std::same_as<W, RhfWaveFunction> ? 2 : 1);
        occupied_[s] = storage.first(no);
        virtuals_[s] = storage.subspan(no, nv);
      }
    }
    Prepare();
  }
  MP2OrbitalWorkspace(CorrelatedOrbitalWorkspace<Reference>& physical,
                      const Columns& occupied, const Columns& virtuals,
                      const EinsumExecutionPolicy& execution = {})
      : physical_(physical),
        phase_(physical.ReferenceState().SCF().Molecule().GetAllocator(),
               physical.ReferenceState()
                   .SCF()
                   .Molecule()
                   .ResourceOwner()
                   ->AvailableBytes()),
        execution_(execution) {
    InitializeColumns();
    for (std::size_t s = 0; s < kChannels; ++s) {
      ArrayRequire(occupied[s].size() <= rank_ && virtuals[s].size() <= rank_,
                   ArrayErrorCode::kShape);
      const auto destination =
          columns_.Span().subspan(s * 2 * rank_, 2 * rank_);
      std::copy(occupied[s].begin(), occupied[s].end(), destination.begin());
      std::copy(virtuals[s].begin(), virtuals[s].end(),
                destination.begin() + rank_);
      occupied_[s] = destination.first(occupied[s].size());
      virtuals_[s] = destination.subspan(rank_, virtuals[s].size());
    }
    Prepare();
  }
  MP2OrbitalWorkspace(const MP2OrbitalWorkspace&) = delete;
  MP2OrbitalWorkspace& operator=(const MP2OrbitalWorkspace&) = delete;
  MP2OrbitalWorkspace(MP2OrbitalWorkspace&&) = delete;
  MP2OrbitalWorkspace& operator=(MP2OrbitalWorkspace&&) = delete;
  ~MP2OrbitalWorkspace() = default;

  std::size_t AmplitudeElements() const {
    return count_;
  }
  std::size_t FieldElements() const {
    return physical_.ValueElements();
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), phase_.Stats().live_bytes);
  }
  std::size_t Allocations() const {
    return phase_.Stats().allocations;
  }
  const Columns& Occupied() const& {
    return occupied_;
  }
  const Columns& Virtuals() const& {
    return virtuals_;
  }
  const Columns& Occupied() const&& = delete;
  const Columns& Virtuals() const&& = delete;

  // Explicit refresh after physical.Update/Jvp/Vjp. A numeric value revision,
  // not an address, protects reuse of the prepared integral/Fock blocks.
  void Update() {
    physical_.ReferenceState().Validate();
    Each([&](auto& block) { block.Refresh(); });
    revision_ = physical_.Revision();
  }
  T ValueResidualInto(std::span<const T> amplitudes, std::span<T> residual) {
    Check(amplitudes, {}, std::array{residual});
    ArrayRequire(residual.size() == count_, ArrayErrorCode::kShape);
    T energy = physical_.ReferenceEnergy(physical_.Values());
    if constexpr (functional == MP2Functional::kHylleraas) {
      energy = T(std::real(energy));
    }
    Each([&](auto& block) {
      energy += block.Value(amplitudes, residual, scratch_.Span());
    });
    return energy;
  }
  // Empty field_direction means zero. Other field spans use physical.Values()
  // order; residual/tangent/seed use the independent amplitude coordinates.
  T JvpInto(std::span<const T> amplitudes, std::span<const T> direction,
            std::span<const T> field_direction, std::span<T> tangent) {
    Check(amplitudes, std::array{direction, field_direction},
          std::array{tangent});
    ArrayRequire(direction.size() == count_ && tangent.size() == count_ &&
                     (field_direction.empty() ||
                      field_direction.size() == FieldElements()),
                 ArrayErrorCode::kShape);
    T energy = field_direction.empty()
                   ? T{}
                   : field_direction[physical_.ReferenceEnergyOffset()];
    if constexpr (functional == MP2Functional::kHylleraas) {
      energy = T(std::real(energy));
    }
    Each([&](auto& block) {
      energy += block.Jvp(amplitudes, direction, field_direction, tangent,
                          scratch_.Span());
    });
    return energy;
  }
  // Real-inner-product VJP: both adjoints add-to, seeds remain unchanged.
  void VjpInto(std::span<const T> amplitudes, T energy_seed,
               std::span<const T> residual_seed, std::span<T> amplitude_bar,
               std::span<T> field_bar) {
    Check(amplitudes, std::array{residual_seed},
          std::array{amplitude_bar, field_bar});
    ArrayRequire(residual_seed.size() == count_ &&
                     amplitude_bar.size() == count_ &&
                     field_bar.size() == FieldElements(),
                 ArrayErrorCode::kShape);
    if constexpr (functional == MP2Functional::kHylleraas) {
      energy_seed = T(std::real(energy_seed));
    }
    Each([&](auto& block) {
      block.Vjp(amplitudes, energy_seed, residual_seed, amplitude_bar,
                field_bar, scratch_.Span());
    });
    field_bar[physical_.ReferenceEnergyOffset()] += energy_seed;
  }

  std::size_t VjpJvpWorkspaceElements() {
    physical_.ReferenceState().Validate();
    ArrayRequire(revision_ == physical_.Revision(), ArrayErrorCode::kLayout);
    std::size_t count = 0;
    Each([&](auto& block) {
      count = std::max(count, block.VjpJvpWorkspaceElements());
    });
    (void)ArrayMultiply(count, sizeof(T));
    return count;
  }
  void VjpJvpInto(std::span<const T> amplitudes, std::span<const T> direction,
                  std::span<const T> field_direction, T energy_seed,
                  T energy_seed_direction, std::span<const T> residual_seed,
                  std::span<const T> residual_seed_direction,
                  std::span<T> amplitude_bar, std::span<T> field_bar,
                  std::span<T> scratch) {
    Check(amplitudes,
          std::array{direction, field_direction, residual_seed,
                     residual_seed_direction},
          std::array{amplitude_bar, field_bar, scratch});
    ArrayRequire(direction.size() == count_ && residual_seed.size() == count_ &&
                     residual_seed_direction.size() == count_ &&
                     amplitude_bar.size() == count_ &&
                     field_bar.size() == FieldElements() &&
                     (field_direction.empty() ||
                      field_direction.size() == FieldElements()),
                 ArrayErrorCode::kShape);
    ArrayRequire(scratch.size() >= VjpJvpWorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    if constexpr (functional == MP2Functional::kHylleraas) {
      energy_seed = T(std::real(energy_seed));
      energy_seed_direction = T(std::real(energy_seed_direction));
    }
    Each([&](auto& block) {
      block.VjpJvp(amplitudes, direction, field_direction, energy_seed,
                   energy_seed_direction, residual_seed,
                   residual_seed_direction, amplitude_bar, field_bar, scratch);
    });
    field_bar[physical_.ReferenceEnergyOffset()] += energy_seed_direction;
  }

  std::size_t ResponseWorkspaceElements() {
    return CorrelatedResponseWorkspaceElements(*this);
  }
  // Solve both implicit responses at a verified t/z root. Field gradients
  // publish only on success; numerical failure invalidates dt/dz.
  SolverReport ResponseInto(std::span<const T> q, std::span<const T> z,
                            std::span<const T> field_direction,
                            std::span<T> direction, std::span<T> z_direction,
                            std::span<T> field_gradient,
                            std::span<T> field_gradient_direction,
                            const LinearSolverOptions& options,
                            SolverWorkspace<NDArraySpace<T>>& krylov,
                            std::span<T> scratch,
                            double root_tolerance = 1e-10) {
    return CorrelatedResponseInto<T>(
        *this, q, z, field_direction, direction, z_direction, field_gradient,
        field_gradient_direction, physical_.Values(), options, krylov, scratch,
        root_tolerance,
        [&](const auto& reads, const auto& writes, auto backing) {
          Check(q, reads, writes);
          CheckOwned(backing);
        });
  }

 private:
  template <std::size_t slot>
  class Block {
    static constexpr bool kSingles = slot < kSinglesBlocks;
    static constexpr bool kRestricted =
        std::same_as<W, RhfWaveFunction> && !kSingles;
    static constexpr bool kOpposite =
        kChannels == 2 && slot == kSinglesBlocks + 1;
    static constexpr std::size_t kPorts = kOpposite ? 6 : 4;
    static constexpr std::size_t kRank = kSingles ? 2 : 4;
    using EPlan = std::conditional_t<
        kSingles, BlockFockMP2SinglesEnergyPlan<T>,
        std::conditional_t<
            kRestricted, RestrictedBlockFockMP2EnergyPlan<T>,
            std::conditional_t<kOpposite, OppositeSpinBlockFockMP2EnergyPlan<T>,
                               BlockFockMP2EnergyPlan<T>>>>;
    using RPlan = std::conditional_t<
        kSingles, BlockFockMP2SinglesResidualPlan<T>,
        std::conditional_t<
            kRestricted, RestrictedBlockFockMP2ResidualPlan<T>,
            std::conditional_t<kOpposite,
                               OppositeSpinBlockFockMP2ResidualPlan<T>,
                               BlockFockMP2ResidualPlan<T>>>>;
    static constexpr ArraySymmetry kSymmetry =
        kRestricted             ? ArraySymmetry::kJointExchange
        : kSingles || kOpposite ? ArraySymmetry::kNone
                                : ArraySymmetry::kAntisymmetricPairs;
    static constexpr SymmetryLayout kLayout =
        kRestricted             ? SymmetryLayout::kCompositeTriangle
        : kSingles || kOpposite ? SymmetryLayout::kDense
                                : SymmetryLayout::kPairs;
    static constexpr ArrayReal<T> kWeight =
        std::same_as<W, RhfWaveFunction> && kSingles ? 2 : 1;
    static constexpr std::size_t kResidual = 3 * kPorts;

   public:
    explicit Block(MP2OrbitalWorkspace& parent) : parent_(parent) {
      const auto no = O(0).size(), nv = V(0).size();
      shapes_[1] = kSingles ? std::array{no, nv, 0UZ, 0UZ}
                            : std::array{no, O(1).size(), nv, V(1).size()};
      shapes_[0] = shapes_[1];
      if constexpr (kRestricted || kOpposite) {
        std::swap(shapes_[0][1], shapes_[0][2]);
      }
      for (std::size_t b = 2; b < kPorts; ++b) {
        const auto n = b % 2 ? V((b - 2) / 2).size() : O((b - 2) / 2).size();
        shapes_[b] = {n, n, 0, 0};
      }
      for (std::size_t b = 0; b < kPorts; ++b) {
        const auto rank = b < 2 ? kRank : 2;
        ContiguousStrides(std::span(shapes_[b]).first(rank),
                          std::span(strides_[b]).first(rank));
      }
      for (std::size_t group = 0; group < 3; ++group) {
        for (std::size_t b = 0; b < kPorts; ++b) {
          memory_.Add(std::span(shapes_[b]).first(b < 2 ? kRank : 2));
        }
      }
      for (std::size_t b = 0; b < 3; ++b) {
        memory_.Add(std::span(shapes_[1]).first(kRank));
      }
      memory_.Add(std::array{1UZ});
      data_ = parent_.template Allocate<T>(memory_.elements);
      std::fill(data_.Span().begin(), data_.Span().end(), T{});
      compact_shape_ = shapes_[1];
      compact_rank_ = kRank;
      if constexpr (kRestricted) {
        compact_shape_[0] =
            PairCount(ArrayMultiply(no, nv), PairKind::kSymmetric);
        compact_rank_ = 1;
      } else if constexpr (!kSingles && !kOpposite) {
        compact_shape_[0] = PairCount(no, PairKind::kAntisymmetric);
        compact_shape_[1] = PairCount(nv, PairKind::kAntisymmetric);
        compact_rank_ = 2;
      }
      ContiguousStrides(std::span(compact_shape_).first(compact_rank_),
                        std::span(compact_strides_).first(compact_rank_));
      count_ = ArrayProduct(std::span(compact_shape_).first(compact_rank_));
      offset_ = parent_.count_;
      parent_.count_ = ArraySizeAdd(parent_.count_, count_);
      for (std::size_t a = 0; a < kRank; ++a) {
        const bool occupied = a < kRank / 2;
        const auto s = Spin(a % (kRank / 2));
        domains_[a] = {parent_.spaces_[s][occupied ? 0 : 1], 1,
                       occupied ? parent_.occupied_[s].size()
                                : parent_.virtuals_[s].size()};
      }
      const auto in = Inputs();
      const std::array ei{in[0], in[1]};
      e_.emplace(parent_.phase_.GetAllocator(), ei, Energy(), kMaxAllocation,
                 parent_.execution_);
      r_.emplace(parent_.phase_.GetAllocator(), in, Full(kResidual),
                 kMaxAllocation, parent_.execution_);
      parent_.scratch_count_ =
          std::max({parent_.scratch_count_, e_->WorkspaceElements(),
                    r_->WorkspaceElements(), e_->JvpWorkspaceElements(ei),
                    e_->VjpWorkspaceElements(ei), r_->JvpWorkspaceElements(in),
                    r_->VjpWorkspaceElements(in)});
    }
    void Refresh() {
      Parameters<false>(parent_.physical_.Values(), InputData());
      for (auto& domain : domains_) {
        domain.version = parent_.physical_.Revision();
      }
    }
    std::span<T> InputData() {
      return data_.Span().first(memory_.offsets[kPorts]);
    }
    void CheckDisjoint(std::span<const std::byte> span) const {
      ArrayRequire(!ArrayRangesOverlap(span.data(), span.size_bytes(),
                                       data_.Span().data(), data_.Bytes()),
                   ArrayErrorCode::kAliasing);
    }
    template <bool reverse, class U>
    void Parameters(std::span<U> fields, std::span<T> local) {
      const auto visit = [&](std::size_t port, std::size_t index, auto view,
                             const auto& at, int sign = 1) {
        const auto source =
            as<std::size_t>(view.data() - fields.data() + view.Offset(at));
        const auto target = memory_.offsets[port] + index;
        if constexpr (reverse) {
          fields[source] += sign == 1 ? local[target] : -local[target];
        } else {
          local[target] += sign == 1 ? fields[source] : -fields[source];
        }
      };
      if constexpr (!reverse) {
        std::fill(local.begin(), local.end(), T{});
      }
      if constexpr (kSingles) {
        const auto f = parent_.physical_.Fock(fields, Spin(0));
        for (std::size_t i = 0; i < O(0).size(); ++i) {
          for (std::size_t a = 0; a < V(0).size(); ++a) {
            visit(0, i * V(0).size() + a, f, std::array{O(0)[i], V(0)[a]});
          }
        }
      } else {
        constexpr auto gblock =
            Physical::kCoulombBlocks == 3 ? slot - kSinglesBlocks : 0;
        const auto g = parent_.physical_.Coulomb(fields, gblock);
        for (std::size_t i = 0; i < O(0).size(); ++i) {
          for (std::size_t j = 0; j < O(1).size(); ++j) {
            for (std::size_t a = 0; a < V(0).size(); ++a) {
              for (std::size_t b = 0; b < V(1).size(); ++b) {
                const auto n = kRestricted || kOpposite
                                   ? ((i * V(0).size() + a) * O(1).size() + j) *
                                             V(1).size() +
                                         b
                                   : ((i * O(1).size() + j) * V(0).size() + a) *
                                             V(1).size() +
                                         b;
                visit(0, n, g, std::array{O(0)[i], V(0)[a], O(1)[j], V(1)[b]});
                if constexpr (!kRestricted && !kOpposite) {
                  visit(0, n, g, std::array{O(0)[i], V(0)[b], O(1)[j], V(1)[a]},
                        -1);
                }
              }
            }
          }
        }
      }
      for (std::size_t b = 2; b < kPorts; ++b) {
        const auto spin = (b - 2) / 2;
        const auto columns = b % 2 ? V(spin) : O(spin);
        const auto f = parent_.physical_.Fock(fields, Spin(spin));
        for (std::size_t p = 0; p < columns.size(); ++p) {
          for (std::size_t q = 0; q < columns.size(); ++q) {
            visit(b, p * columns.size() + q, f,
                  std::array{columns[p], columns[q]});
          }
        }
      }
    }
    T Value(std::span<const T> q, std::span<T> residual, std::span<T> scratch) {
      Expand(q);
      const auto in = Inputs();
      r_->Execute(in, Full(kResidual), scratch);
      ConvertSymmetryInto(Dense(kResidual).AsConst(), Compact(residual));
      e_->Execute(std::array{in[0], in[1]}, Energy(), scratch);
      if constexpr (functional == MP2Functional::kHylleraas) {
        return T(std::real(
            Storage(kResidual + 3)[0] +
            Pairing(Storage<const T>(1), Storage<const T>(kResidual))));
      }
      return kWeight * Storage(kResidual + 3)[0];
    }
    T Jvp(std::span<const T> q, std::span<const T> dq,
          std::span<const T> fields, std::span<T> residual,
          std::span<T> scratch) {
      Expand(q);
      auto directions = StorageGroup(1);
      if (fields.empty()) {
        std::fill(directions.begin(), directions.end(), T{});
      } else {
        Parameters<false>(fields, directions);
      }
      ConvertSymmetryJvpInto(Compact(q), Dense(1).AsConst(), Slice(dq),
                             Input(1, 1).Storage());
      const auto ports = Ports<1, const T>();
      const auto in = Inputs();
      r_->JvpInto(in, ports, Storage(kResidual + 2), scratch);
      ConvertSymmetryJvpInto(Dense(kResidual).AsConst(), Compact(q),
                             Storage<const T>(kResidual + 2), Slice(residual));
      std::array<T, 1> de{};
      e_->JvpInto(std::array{in[0], in[1]}, std::array{ports[0], ports[1]}, de,
                  scratch);
      if constexpr (functional == MP2Functional::kHylleraas) {
        r_->Execute(in, Full(kResidual), scratch);
        return T(std::real(
            de[0] + Pairing(ports[1], Storage<const T>(kResidual)) +
            Pairing(Storage<const T>(1), Storage<const T>(kResidual + 2))));
      }
      return kWeight * de[0];
    }
    void Vjp(std::span<const T> q, T seed, std::span<const T> rseed,
             std::span<T> qbar, std::span<T> fields, std::span<T> scratch) {
      Expand(q);
      auto adjoints = StorageGroup(2);
      std::fill(adjoints.begin(), adjoints.end(), T{});
      const auto in = Inputs();
      const auto ports = Ports<2, T>();
      const std::array<T, 1> eseed{seed * kWeight};
      e_->VjpInto(std::array{in[0], in[1]}, eseed,
                  std::array{ports[0], ports[1]}, scratch);
      const auto expanded = Storage(kResidual + 1);
      std::fill(expanded.begin(), expanded.end(), T{});
      ConvertSymmetryVjpInto(Dense(kResidual).AsConst(), Compact(rseed),
                             Slice(rseed), expanded);
      if constexpr (functional == MP2Functional::kHylleraas) {
        r_->Execute(in, Full(kResidual), scratch);
        for (std::size_t k = 0; k < expanded.size(); ++k) {
          expanded[k] += seed * MetricAt(Storage<const T>(1), k);
          ports[1][k] += seed * MetricAt(Storage<const T>(kResidual), k);
        }
      }
      r_->VjpInto(in, std::span<const T>(expanded), ports, scratch);
      ConvertSymmetryVjpInto(Compact(q), Dense(1).AsConst(), ports[1],
                             Slice(qbar));
      Parameters<true>(fields, adjoints);
    }

    std::size_t VjpJvpWorkspaceElements() {
      const auto in = Inputs();
      auto count =
          std::max(e_->VjpJvpWorkspaceElements(std::array{in[0], in[1]}),
                   r_->VjpJvpWorkspaceElements(in));
      if constexpr (functional == MP2Functional::kHylleraas) {
        count = std::max(
            {count, r_->WorkspaceElements(), r_->JvpWorkspaceElements(in)});
      }
      return count;
    }
    void VjpJvp(std::span<const T> q, std::span<const T> dq,
                std::span<const T> field_direction, T seed, T dseed,
                std::span<const T> rseed, std::span<const T> drseed,
                std::span<T> qbar, std::span<T> fields, std::span<T> scratch) {
      Expand(q);
      const auto directions = StorageGroup(1), adjoints = StorageGroup(2);
      if (field_direction.empty()) {
        std::fill(directions.begin(), directions.end(), T{});
      } else {
        Parameters<false>(field_direction, directions);
      }
      ConvertSymmetryJvpInto(Compact(q), Dense(1).AsConst(), Slice(dq),
                             Input(1, 1).Storage());
      std::fill(adjoints.begin(), adjoints.end(), T{});
      const auto in = Inputs();
      const auto d = Ports<1, const T>();
      const auto bars = Ports<2, T>();
      const std::array<T, 1> eseed{seed * kWeight}, deseed{dseed * kWeight};
      e_->VjpJvpInto(std::array{in[0], in[1]}, std::array{d[0], d[1]}, eseed,
                     deseed, std::array{bars[0], bars[1]}, scratch);
      const auto expanded = Storage(kResidual + 1),
                 dexpanded = Storage(kResidual + 2);
      if constexpr (functional == MP2Functional::kHylleraas) {
        r_->Execute(in, Full(kResidual), scratch);
        r_->JvpInto(in, d, dexpanded, scratch);
        // The explicit <t,M R> term differentiates both the left amplitude
        // and the residual seed; neither contribution belongs to RS energy.
        for (std::size_t k = 0; k < expanded.size(); ++k) {
          bars[1][k] += dseed * MetricAt(Storage<const T>(kResidual), k) +
                        seed * MetricAt(std::span<const T>(dexpanded), k);
        }
      }
      std::fill(expanded.begin(), expanded.end(), T{});
      std::fill(dexpanded.begin(), dexpanded.end(), T{});
      ConvertSymmetryVjpInto(Dense(kResidual).AsConst(), Compact(rseed),
                             Slice(rseed), expanded);
      ConvertSymmetryVjpInto(Dense(kResidual).AsConst(), Compact(drseed),
                             Slice(drseed), dexpanded);
      if constexpr (functional == MP2Functional::kHylleraas) {
        for (std::size_t k = 0; k < expanded.size(); ++k) {
          expanded[k] += seed * MetricAt(Storage<const T>(1), k);
          dexpanded[k] += dseed * MetricAt(Storage<const T>(1), k) +
                          seed * MetricAt(d[1], k);
        }
      }
      r_->VjpJvpInto(in, d, std::span<const T>(expanded),
                     std::span<const T>(dexpanded), bars, scratch);
      ConvertSymmetryVjpInto(Compact(q), Dense(1).AsConst(), bars[1],
                             Slice(qbar));
      Parameters<true>(fields, adjoints);
    }

   private:
    // Hilbert metric in full raw amplitudes; compression adjoints supply the
    // representative multiplicities. R spatial amplitudes have a spin metric.
    T MetricAt(std::span<const T> x, std::size_t k) const {
      if constexpr (kRestricted) {
        const auto nv = shapes_[1][2];
        const auto pair = ArrayMultiply(nv, nv);
        const auto exchange = ((k / pair) * nv + k % nv) * nv + (k / nv) % nv;
        return T{2} * x[k] - x[exchange];
      } else if constexpr (kOpposite) {
        return x[k];
      } else {
        return T{.25} * x[k];
      }
    }
    T Pairing(std::span<const T> x, std::span<const T> y) const {
      T value{};
      for (std::size_t k = 0; k < x.size(); ++k) {
        value += ArrayConjugate(x[k]) * MetricAt(y, k);
      }
      return value;
    }
    static constexpr std::size_t Spin(std::size_t which) {
      if constexpr (kChannels == 1) {
        return 0;
      } else if constexpr (kSingles) {
        return slot;
      } else if constexpr (kOpposite) {
        return which;
      } else {
        return slot == kSinglesBlocks ? 0 : 1;
      }
    }
    auto O(std::size_t which) const {
      return parent_.occupied_[Spin(which)];
    }
    auto V(std::size_t which) const {
      return parent_.virtuals_[Spin(which)];
    }
    template <class U>
    auto Slice(std::span<U> data) const {
      return data.subspan(offset_, count_);
    }
    template <class U = T>
    std::span<U> Storage(std::size_t slot_index) {
      return memory_.Bind(data_.Span(), slot_index);
    }
    std::span<T> StorageGroup(std::size_t group) {
      const auto begin = memory_.offsets[group * kPorts];
      return data_.Span().subspan(
          begin, memory_.offsets[(group + 1) * kPorts] - begin);
    }
    NDArray<T> Input(std::size_t port, std::size_t group = 0) {
      const auto rank = port < 2 ? kRank : 2;
      return {Storage(group * kPorts + port),
              std::span(shapes_[port]).first(rank),
              std::span(strides_[port]).first(rank)};
    }
    NDArray<T> Full(std::size_t slot_index) {
      return {Storage(slot_index), std::span(shapes_[1]).first(kRank),
              std::span(strides_[1]).first(kRank)};
    }
    NDArray<T> Energy() {
      return {Storage(kResidual + 3), {}, {}};
    }
    auto Dense(std::size_t slot_index) {
      const auto view = slot_index == 1 ? Input(1) : Full(slot_index);
      return SymmetryView<T>::Trusted(view, std::span(domains_).first(kRank),
                                      kSymmetry);
    }
    template <class U>
    auto Compact(std::span<U> data) {
      return SymmetryView<U>::Trusted(
          NDArray<U>(Slice(data),
                     std::span(compact_shape_).first(compact_rank_),
                     std::span(compact_strides_).first(compact_rank_)),
          std::span(domains_).first(kRank), kSymmetry, kLayout);
    }
    void Expand(std::span<const T> q) {
      ConvertSymmetryInto(Compact(q), Dense(1));
    }
    auto Inputs() {
      return [&]<std::size_t... b>(std::index_sequence<b...>) {
        return std::array{Input(b).AsConst()...};
      }(std::make_index_sequence<kPorts>{});
    }
    template <std::size_t group, class U>
    auto Ports() {
      return [&]<std::size_t... b>(std::index_sequence<b...>) {
        return std::array<std::span<U>, kPorts>{
            Storage<U>(group * kPorts + b)...};
      }(std::make_index_sequence<kPorts>{});
    }
    MP2OrbitalWorkspace& parent_;
    std::array<std::array<std::size_t, 4>, kPorts> shapes_{};
    std::array<std::array<std::ptrdiff_t, 4>, kPorts> strides_{};
    std::array<std::size_t, 4> compact_shape_{};
    std::array<std::ptrdiff_t, 4> compact_strides_{};
    std::array<IndexSpace, 4> domains_{};
    std::size_t compact_rank_ = 0, count_ = 0, offset_ = 0;
    TensorMemoryPlan<T, 3 * kPorts + 4> memory_;
    Buffer<T> data_;
    std::optional<EPlan> e_;
    std::optional<RPlan> r_;
  };
  template <std::size_t... b>
  static auto EmptyBlocks(std::index_sequence<b...>)
      -> std::tuple<std::optional<Block<b>>...>;
  using Blocks = decltype(EmptyBlocks(std::make_index_sequence<kBlocks>{}));
  template <class F>
  void Each(F&& fn) {
    std::apply([&](auto&... b) { (fn(*b), ...); }, blocks_);
  }
  template <class U>
  Buffer<U> Allocate(std::size_t n) {
    auto result = Buffer<U>::Create(phase_.GetAllocator(), n);
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result).Value();
  }
  void InitializeColumns() {
    physical_.ReferenceState().Validate();
    rank_ = physical_.ReferenceState().SCF().Report().rank;
    columns_ = Allocate<std::size_t>(ArrayMultiply(2 * kChannels, rank_));
  }
  void Prepare() {
    const auto& scf = physical_.ReferenceState().SCF();
    for (std::size_t s = 0; s < kChannels; ++s) {
      for (std::size_t domain = 0; domain < 2; ++domain) {
        const auto columns = domain ? virtuals_[s] : occupied_[s];
        BasisHash hash;
        hash.Text("autoqc-rsmp2-space-v1");
        for (auto byte : scf.Identity()) {
          hash.Byte(byte);
        }
        hash.Word(s);
        hash.Word(domain);
        hash.Word(columns.size());
        for (std::size_t k = 0; k < columns.size(); ++k) {
          const auto p = columns[k];
          ArrayRequire(p < rank_ && (domain ? scf.Occupations(s)[p] == 0
                                            : scf.Occupations(s)[p] > 0),
                       ArrayErrorCode::kLayout);
          ArrayRequire(std::find(columns.begin(), columns.begin() + k, p) ==
                           columns.begin() + k,
                       ArrayErrorCode::kLayout);
          hash.Word(p);
        }
        const auto digest = hash.Finish();
        std::uint64_t identity = 0;
        for (std::size_t k = 0; k < 8; ++k) {
          identity = (identity << 8) | digest[k];
        }
        spaces_[s][domain] = identity ? identity : 1;
      }
    }
    [&]<std::size_t... b>(std::index_sequence<b...>) {
      (std::get<b>(blocks_).emplace(*this), ...);
    }(std::make_index_sequence<kBlocks>{});
    scratch_ = Allocate<T>(scratch_count_);
    Update();
  }
  void CheckOwned(std::span<const std::byte> storage) {
    for (const auto region :
         {std::pair<const void*, std::size_t>{this, sizeof(*this)},
          {columns_.Span().data(), columns_.Bytes()},
          {scratch_.Span().data(), scratch_.Bytes()}}) {
      ArrayRequire(!ArrayRangesOverlap(storage.data(), storage.size_bytes(),
                                       region.first, region.second),
                   ArrayErrorCode::kAliasing);
    }
    Each([&](auto& block) { block.CheckDisjoint(storage); });
  }
  void Check(std::span<const T> q, std::span<const std::span<const T>> reads,
             std::span<const std::span<T>> writes) {
    physical_.ReferenceState().Validate();
    ArrayRequire(revision_ == physical_.Revision(), ArrayErrorCode::kLayout);
    ArrayRequire(q.size() == count_, ArrayErrorCode::kShape);
    const auto overlap = [](auto out, const void* p, std::size_t n) {
      ArrayRequire(!ArrayRangesOverlap(out.data(), out.size_bytes(), p, n),
                   ArrayErrorCode::kAliasing);
    };
    const auto own = [&](auto span) { CheckOwned(std::as_bytes(span)); };
    own(q);
    for (auto r : reads) {
      own(r);
    }
    for (std::size_t i = 0; i < writes.size(); ++i) {
      const auto w = writes[i];
      own(w);
      overlap(w, physical_.Values().data(), physical_.Values().size_bytes());
      overlap(w, q.data(), q.size_bytes());
      overlap(w, reads.data(), reads.size_bytes());
      overlap(w, writes.data(), writes.size_bytes());
      for (auto r : reads) {
        overlap(w, r.data(), r.size_bytes());
      }
      for (std::size_t j = 0; j < i; ++j) {
        overlap(w, writes[j].data(), writes[j].size_bytes());
      }
    }
  }
  Physical& physical_;
  BudgetAllocator<> phase_;
  EinsumExecutionPolicy execution_;
  Buffer<std::size_t> columns_;
  Columns occupied_{}, virtuals_{};
  std::array<std::array<std::uint64_t, 2>, kChannels> spaces_{};
  std::size_t rank_ = 0, revision_ = 0, count_ = 0, scratch_count_ = 0;
  Blocks blocks_;
  Buffer<T> scratch_;
};

struct OOMPOptions {
  double gradient_tolerance = 1e-6, max_step = .15, armijo = 1e-4;
  std::size_t max_iterations = 50, history = 8, line_search_steps = 16;
  LinearSolverOptions inner = [] {
    LinearSolverOptions options;
    options.max_iterations = 512;
    options.tolerance.absolute = options.tolerance.relative = 1e-13;
    return options;
  }();
  void Validate() const {
    inner.Validate();
    ArrayRequire(std::isfinite(gradient_tolerance) && gradient_tolerance > 0 &&
                     std::isfinite(max_step) && max_step > 0 &&
                     std::isfinite(armijo) && armijo > 0 && armijo < 1 &&
                     history > 0 && line_search_steps > 0,
                 ArrayErrorCode::kNumeric);
  }
};

struct OOMPReport {
  MP2Functional functional = MP2Functional::kRS;
  std::size_t perturbation_order = 2;
  SolverStatus status = SolverStatus::kPartial;
  SolverStatus primal_status = SolverStatus::kPartial,
               adjoint_status = SolverStatus::kPartial;
  double initial_energy = 0, total_energy = 0, reference_energy = 0,
         imaginary_energy = 0, gradient_norm = 0, primal_residual = 0,
         adjoint_residual = 0;
  std::size_t iterations = 0, evaluations = 0, backtracks = 0,
              inner_failures = 0, bfgs_updates = 0, bfgs_restarts = 0,
              frozen_core = 0;
  std::array<std::size_t, 2> coordinates{};
  std::size_t result_bytes = 0, resident_allocation_bytes = 0,
              external_payload_bytes = 0, hot_controlled_allocations = 0;
  bool output_valid = false, unbounded_external = true;
};

// Public MP result names retain their original ownership/borrow contract.
template <class Reference, class Work>
class OOMPResult : public CorrelatedOrbitalResult<Reference, OOMPReport> {
 public:
  using T = Reference::Scalar;
  static constexpr std::size_t kPerturbationOrder = Work::kPerturbationOrder;
  std::span<const T> Corrections() const& {
    ArrayRequire(this->report_.output_valid, ArrayErrorCode::kNumeric);
    return corrections_;
  }
  std::span<const T> Corrections() const&& = delete;
  OOMPResult(const OOMPResult&) = delete;
  OOMPResult& operator=(const OOMPResult&) = delete;
  OOMPResult(OOMPResult&&) = default;
  OOMPResult& operator=(OOMPResult&&) = delete;
  ~OOMPResult() = default;

 private:
  template <class, class>
  friend class OOMPMethod;
  explicit OOMPResult(Reference reference)
      : CorrelatedOrbitalResult<Reference, OOMPReport>(std::move(reference)) {}
  std::array<T, kPerturbationOrder + 1> corrections_{};
};

template <class Reference, class Work>
class DistributedOOMPResult;

template <class Reference, class Work>
class OOMPMethod {
 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  static constexpr bool kDistributed =
      Work::kPerturbationOrder > 2 &&
      (std::same_as<W, GhfWaveFunction> || std::same_as<W, UhfWaveFunction> ||
       std::same_as<W, RhfWaveFunction> || std::same_as<W, RohfWaveFunction>);
  using MethodType = Method<
      typename Reference::HamiltonianType,
      CorrelatedWaveFunction<W, OrbitalOptimizedSpec<typename Work::Spec>>>;
  template <class Method>
    requires std::same_as<
                 decltype(std::declval<const Method&>().ReferenceState()),
                 const Reference&>
  explicit OOMPMethod(const Method& method)
      : reference_(method.ReferenceState()),
        frozen_core_(method.FrozenCore()),
        backend_(method.Backend()),
        execution_(method.Execution()) {
    if constexpr (Work::kPerturbationOrder > 2) {
      static_assert(
          std::same_as<
              typename Method::MethodType::WaveFunctionType::SpecificationType,
              typename Work::Spec>);
    }
  }
  OOMPMethod WithOptions(OOMPOptions options) const {
    options.Validate();
    auto configured = *this;
    configured.options_ = options;
    return configured;
  }
  OOMPMethod WithGradientTolerance(double tolerance) const {
    auto options = options_;
    options.gradient_tolerance = tolerance;
    return WithOptions(options);
  }
  OOMPMethod WithMaxIterations(std::size_t count) const {
    auto options = options_;
    options.max_iterations = count;
    return WithOptions(options);
  }
  auto Run(ExecutionContext& context, std::span<const T> initial = {}) const
    requires kDistributed;

#if defined(AUTOQC_USE_HDF5)
  auto Run(ScratchSession& scratch, std::span<const T> initial = {}) const
    requires kDistributed;
  ScratchPath SaveCheckpoint(
      ScratchSession& session,
      const DistributedOOMPResult<Reference, Work>& result,
      std::string_view name, std::uint64_t generation) const
    requires kDistributed;
  auto LoadCheckpoint(ExecutionContext& context, std::string_view path,
                      std::uint64_t generation = 0) const
    requires kDistributed;
  auto RunFromCheckpoint(ExecutionContext& context, std::string_view path,
                         std::uint64_t generation = 0) const
    requires kDistributed;
  auto RunFromCheckpoint(ScratchSession& scratch, std::string_view path,
                         std::uint64_t generation = 0) const
    requires kDistributed;
#endif
  template <class Consume>
  void WithHessian(const OOMPResult<Reference, Work>& result, Consume&& consume,
                   double root_tolerance = 1e-10) const {
    ArrayRequire(result.Report().frozen_core == frozen_core_,
                 ArrayErrorCode::kLayout);
    WithCorrelatedHessian<Work>(reference_, result, backend_, execution_,
                                options_.inner, root_tolerance,
                                std::as_bytes(std::span(this, 1)),
                                std::forward<Consume>(consume));
  }
  SolverReport HessianInto(const OOMPResult<Reference, Work>& result,
                           std::span<const T> direction, std::span<T> output,
                           double root_tolerance = 1e-10) const {
    CheckCorrelatedHessianOutput(result, direction, output);
    SolverReport report;
    WithHessian(
        result, [&](auto& apply) { report = apply(direction, output); },
        root_tolerance);
    return report;
  }
  OOMPResult<Reference, Work> Run(std::span<const T> initial_point = {}) const {
#ifdef _OPENMP
    ArrayRequire(omp_get_level() == 0, ArrayErrorCode::kThread);
#endif
    options_.Validate();
    reference_.Validate();
    for (auto value : initial_point) {
      ArrayRequire(SolverFinite(value), ArrayErrorCode::kNumeric);
    }
    const auto threading = ThreadingFor(execution_);
    threading.Validate(execution_.blas, execution_.max_threads);
    const BlasThreadScope threads(threading.blas_threads);
    const auto& scf = reference_.SCF();
    const auto owner = scf.Molecule().ResourceOwner();
    ArrayRequire(static_cast<bool>(owner), ArrayErrorCode::kWorkspace);
    const auto allocator = scf.Molecule().GetAllocator();
    const EinsumExecutionPolicy execution{
        execution_.max_threads,
        execution_.mode == ExecutionMode::kSerial ? EinsumThreading::kSerial
        : execution_.mode == ExecutionMode::kInnerBlas ? EinsumThreading::kGemm
                                                       : EinsumThreading::kAuto,
        execution_.blas};
    using Physical = CorrelatedOrbitalWorkspace<Reference>;
    constexpr auto sets = Physical::kCoefficientSets,
                   channels = Physical::kFockChannels;
    OOMPResult<Reference, Work> result(reference_);
    auto& report = result.report_;
    report.functional = Work::kFunctional;
    report.perturbation_order = Work::kPerturbationOrder;
    report.frozen_core = frozen_core_;
    const auto external = WithCorrelatedOrbitalWorkspace(
        reference_, backend_, execution_, [&](Physical& physical) {
          Work method(physical, frozen_core_, execution);
          BudgetAllocator phase(allocator, owner->AvailableBytes());
          const auto allocate = [&](std::size_t n) {
            return AllocateSolverBuffer<T>(phase.GetAllocator(), n);
          };
          const auto base = physical.BaseCoefficients();
          const auto rank = scf.Report().rank, rows = base[0].shape()[0];
          std::array<std::optional<SCFOrbitalChart>, sets> charts;
          std::array<Buffer<T>, sets> cb;
          typename Physical::Adjoints cbars{};
          std::size_t chart_scratch_count = 0;
          for (std::size_t s = 0; s < sets; ++s) {
            ArrayRequire(!base[s].IsConjugated() && base[s].IsNonOverlapping(),
                         ArrayErrorCode::kLayout);
            // Check only the metric, not a canonical Fock gauge (ROHF differs).
            auto sc = allocate(ArrayMultiply(rows, rank));
            auto gram = allocate(ArrayMultiply(rank, rank));
            NDArray<T, 2> product(sc.Span(), {rows, rank}),
                metric(gram.Span(), {rank, rank});
            ArrayRequire(
                MatmulWorkspace(scf.Overlap(), base[s], product) == 0 &&
                    MatmulWorkspace(base[s].Adjoint(), product.AsConst(),
                                    metric) == 0,
                ArrayErrorCode::kWorkspace);
            MatmulInto(execution, scf.Overlap(), base[s], product);
            MatmulInto(execution, base[s].Adjoint(), product.AsConst(), metric);
            for (std::size_t p = 0; p < rank; ++p) {
              for (std::size_t q = 0; q < rank; ++q) {
                ArrayRequire(
                    SolverFinite(metric.At({p, q})) &&
                        std::abs(metric.At({p, q}) - T(p == q)) <= 1e-8,
                    ArrayErrorCode::kNumeric);
              }
            }
            constexpr auto occupation_rows = sets == 2 ? 1 : channels;
            auto occupations = AllocateSolverBuffer<double>(
                phase.GetAllocator(), ArrayMultiply(occupation_rows, rank));
            auto active =
                AllocateSolverBuffer<std::uint8_t>(phase.GetAllocator(), rank);
            std::fill(active.Span().begin(), active.Span().end(),
                      std::uint8_t{1});
            for (std::size_t h = 0; h < occupation_rows; ++h) {
              const auto spin = sets == 2 ? s : h;
              for (std::size_t p = 0; p < rank; ++p) {
                const auto n = scf.Occupations(spin)[p];
                occupations.Span()[h * rank + p] = n;
                const auto o = method.Occupied()[spin];
                if (n > 0 && std::find(o.begin(), o.end(), p) == o.end()) {
                  active.Span()[p] = 0;
                }
              }
            }
            charts[s].emplace(NDArray<const double, 2>(occupations.Span(),
                                                       {occupation_rows, rank}),
                              phase.GetAllocator(), active.Span(),
                              owner->AvailableBytes());
            const auto count = charts[s]->Coordinates();
            result.offsets_[s + 1] = ArraySizeAdd(result.offsets_[s], count);
            report.coordinates[s] = count;
            result.pairs_[s] =
                AllocateSolverBuffer<SCFOrbitalChart::Pair>(allocator, count);
            std::ranges::copy(charts[s]->Pairs(),
                              result.pairs_[s].Span().begin());
            result.coefficients_[s] =
                AllocateSolverBuffer<T>(allocator, base[s].Storage().size());
            std::ranges::copy(base[s].Storage(),
                              result.coefficients_[s].Span().begin());
            cb[s] = allocate(base[s].Storage().size());
            cbars[s] = cb[s].Span();
            chart_scratch_count =
                std::max(chart_scratch_count,
                         charts[s]->RotateVjpWorkspaceElements(rows));
          }
          const auto count = method.AmplitudeElements(),
                     coordinates = result.offsets_.back();
          ArrayRequire(
              initial_point.empty() || initial_point.size() == coordinates,
              ArrayErrorCode::kShape);
          result.amplitudes_ = AllocateSolverBuffer<T>(allocator, count);
          result.lambda_ = AllocateSolverBuffer<T>(allocator, count);
          result.point_ = AllocateSolverBuffer<T>(allocator, coordinates);
          result.gradient_ = AllocateSolverBuffer<T>(allocator, coordinates);
          auto q = result.amplitudes_.Span(), z = result.lambda_.Span(),
               point = result.point_.Span(), gradient = result.gradient_.Span();
          std::fill(point.begin(), point.end(), T{});
          if (!initial_point.empty()) {
            std::ranges::copy(initial_point, point.begin());
          }
          auto r = allocate(count), rhs = allocate(count),
               qbar = allocate(count), seed = allocate(count),
               fields = allocate(method.FieldElements());
          auto physical_scratch = allocate(physical.VjpWorkspaceElements()),
               chart_scratch = allocate(chart_scratch_count);
          auto trial = allocate(coordinates), direction = allocate(coordinates),
               old_gradient = allocate(coordinates),
               step = allocate(coordinates), difference = allocate(coordinates);
          NDArraySpace<T> inner(count);
          NDArraySpace<T, double> outer(coordinates);
          auto inner_options = options_.inner;
          inner_options.restart =
              std::max(1UZ, std::min(count, inner_options.restart));
          inner_options.execution = {threading.blas_threads, execution_.blas};
          const auto krylov_plan = [&] {
            if constexpr (Work::kPerturbationOrder > 2) {
              return method.RootWorkspace(inner_options,
                                          owner->AvailableBytes());
            } else {
              return GmresWorkspace(inner, inner_options,
                                    owner->AvailableBytes());
            }
          }();
          auto krylov_data = krylov_plan.Allocate(phase.GetAllocator());
          if (!krylov_data) {
            throw std::bad_alloc();
          }
          std::optional<SolverWorkspace<NDArraySpace<T>>> krylov;
          if constexpr (Work::kPerturbationOrder == 2) {
            krylov.emplace(krylov_plan, inner, krylov_data.Value().Span());
          }
          const auto summarize = [](const auto& blocks) {
            SolverReport combined;
            combined.status = SolverStatus::kConverged;
            combined.Verify(0);
            for (const auto& block : blocks) {
              if (block.status != SolverStatus::kConverged) {
                return block;
              }
              combined.threshold =
                  std::hypot(combined.threshold, block.threshold);
              combined.iterations =
                  ArraySizeAdd(combined.iterations, block.iterations);
              combined.Verify(
                  std::hypot(combined.true_residual, block.true_residual));
            }
            return combined;
          };
          const auto bfgs_plan =
              BFGSWorkspace(outer, options_.history, owner->AvailableBytes());
          auto bfgs_data = bfgs_plan.Allocate(phase.GetAllocator());
          if (!bfgs_data) {
            throw std::bad_alloc();
          }
          SolverWorkspace bfgs(bfgs_plan, outer, bfgs_data.Value().Span());
          const auto vector = [](auto data) {
            return NDArray<typename decltype(data)::element_type, 1>(
                data, {data.size()});
          };
          const auto flat = [](auto view) {
            ArrayRequire(view.strides()[0] == 1, ArrayErrorCode::kLayout);
            return std::span(view.data(), view.Size());
          };
          const auto zero = [](auto data) {
            std::fill(data.begin(), data.end(), T{});
          };
          const auto identity = [&](auto x, auto y, SolverStep) {
            inner.Copy(x, y);
          };
          const auto clear_bars = [&] {
            zero(qbar.Span());
            zero(fields.Span());
          };
          const auto op = [&](auto x, auto y) {
            (void)method.JvpInto(q, flat(x), {}, flat(y));
          };
          const auto adjoint = [&](auto x, auto y) {
            clear_bars();
            method.VjpInto(q, T{}, flat(x), qbar.Span(), fields.Span());
            inner.Copy(vector(qbar.Span()), y);
          };
          struct Evaluation {
            SolverStatus status = SolverStatus::kPartial;
            SolverReport primal, adjoint;
            T energy{};
            double reference = 0, norm = 0;
          };
          const auto evaluate = [&](std::span<const T> x) {
            ++report.evaluations;
            Evaluation value;
            typename Physical::Coefficients c = base;
            for (std::size_t s = 0; s < sets; ++s) {
              const auto out = result.CoefficientView(s);
              NDArray<T, 2> target(result.coefficients_[s].Span(), {rows, rank},
                                   {out.strides()[0], out.strides()[1]},
                                   out.Origin());
              const auto xs =
                  x.subspan(result.offsets_[s], report.coordinates[s]);
              charts[s]->RotateInto(base[s], vector(xs), target);
              c[s] = target.AsConst();
            }
            physical.Update(c);
            method.Update();
            value.reference =
                std::real(physical.ReferenceEnergy(physical.Values()));
            if constexpr (Work::kPerturbationOrder > 2) {
              value.primal = summarize(method.SolveInto(
                  q, inner_options, krylov_data.Value().Span()));
            } else {
              zero(q);
              (void)method.ValueResidualInto(q, r.Span());
              for (std::size_t k = 0; k < count; ++k) {
                rhs.Span()[k] = -r.Span()[k];
              }
              value.primal = GmresInto(inner, op, identity, vector(rhs.Span()),
                                       vector(q), inner_options, *krylov);
            }
            value.status = value.primal.status;
            if (value.status != SolverStatus::kConverged) {
              ++report.inner_failures;
              return value;
            }
            value.energy = method.ValueResidualInto(q, r.Span());
            zero(seed.Span());
            clear_bars();
            method.VjpInto(q, T{1}, seed.Span(), qbar.Span(), fields.Span());
            for (std::size_t k = 0; k < count; ++k) {
              rhs.Span()[k] = -qbar.Span()[k];
            }
            if constexpr (Work::kPerturbationOrder > 2) {
              value.adjoint = summarize(method.AdjointInto(
                  q, rhs.Span(), z, inner_options, krylov_data.Value().Span()));
            } else {
              zero(z);
              value.adjoint =
                  GmresInto(inner, adjoint, identity, vector(rhs.Span()),
                            vector(z), inner_options, *krylov);
            }
            value.status = value.adjoint.status;
            if (value.status != SolverStatus::kConverged) {
              ++report.inner_failures;
              return value;
            }
            clear_bars();
            method.VjpInto(q, T{1}, z, qbar.Span(), fields.Span());
            // Verify the full physical residual and Lagrangian stationarity
            // after both solves; an iterative solver estimate alone is
            // insufficient.
            value.primal.true_residual = inner.Norm(vector(r.Span()));
            value.adjoint.true_residual = inner.Norm(vector(qbar.Span()));
            if (!SolverFinite(value.energy) ||
                !std::isfinite(value.primal.true_residual) ||
                !std::isfinite(value.adjoint.true_residual)) {
              value.status = SolverStatus::kNonfinite;
              ++report.inner_failures;
              return value;
            }
            if (value.primal.true_residual > value.primal.threshold ||
                value.adjoint.true_residual > value.adjoint.threshold) {
              if (value.primal.true_residual > value.primal.threshold) {
                value.primal.status = SolverStatus::kIterationLimit;
              }
              if (value.adjoint.true_residual > value.adjoint.threshold) {
                value.adjoint.status = SolverStatus::kIterationLimit;
              }
              value.status = SolverStatus::kIterationLimit;
              ++report.inner_failures;
              return value;
            }
            // MP energies are real for the supported Hermitian Hamiltonians.
            // Near an intruder, small absolute root residuals alone do not
            // control energy error; reject the trial rather than discard Im E.
            const auto energy_scale = std::max(1., std::abs(value.reference));
            const auto energy_tolerance =
                std::max(inner_options.tolerance.Threshold(energy_scale),
                         64 * std::numeric_limits<ArrayReal<T>>::epsilon() *
                             energy_scale);
            const auto defect =
                inner.Norm(vector(z)) * value.primal.true_residual +
                inner.Norm(vector(q)) * value.adjoint.true_residual;
            if (!std::isfinite(defect) || defect > energy_tolerance ||
                std::abs(std::imag(value.energy)) > energy_tolerance) {
              value.status = SolverStatus::kInvalidAssumption;
              ++report.inner_failures;
              return value;
            }
            for (auto bar : cbars) {
              zero(bar);
            }
            physical.VjpInto(c, fields.Span(), cbars, physical_scratch.Span());
            zero(gradient);
            for (std::size_t s = 0; s < sets; ++s) {
              const auto cs = c[s];
              const NDArray<const T, 2> bar(cbars[s], {rows, rank},
                                            {cs.strides()[0], cs.strides()[1]},
                                            cs.Origin());
              const auto xs =
                  x.subspan(result.offsets_[s], report.coordinates[s]);
              charts[s]->RotateVjpInto(
                  base[s], vector(xs), bar,
                  gradient.subspan(result.offsets_[s], report.coordinates[s]),
                  chart_scratch.Span());
            }
            value.norm = outer.Norm(vector(gradient));
            if (!std::isfinite(value.norm)) {
              value.status = SolverStatus::kNonfinite;
              ++report.inner_failures;
            }
            return value;
          };
          auto result_bytes = ArraySizeAdd(
              ArraySizeAdd(result.amplitudes_.Bytes(), result.lambda_.Bytes()),
              ArraySizeAdd(result.point_.Bytes(), result.gradient_.Bytes()));
          for (std::size_t s = 0; s < sets; ++s) {
            result_bytes = ArraySizeAdd(
                result_bytes, ArraySizeAdd(result.coefficients_[s].Bytes(),
                                           result.pairs_[s].Bytes()));
          }
          report.result_bytes = result_bytes;
          const auto n = scf.Molecule().NumAOs(scf.Frame().representation);
          report.resident_allocation_bytes = ArraySizeAdd(
              result_bytes,
              ArraySizeAdd(
                  ArrayMultiply(ArrayProduct(std::array{n, n, n, n}),
                                sizeof(double)),
                  ArraySizeAdd(phase.Stats().live_bytes,
                               ArraySizeAdd(physical.Bytes() - sizeof(physical),
                                            method.Bytes() - sizeof(method)))));
          const auto allocations = phase.Stats().allocations +
                                   method.Allocations() +
                                   physical.Allocations();
          auto accepted = OptimizeCorrelatedOrbitalsInto(
              outer, bfgs, vector(point), vector(gradient),
              vector(trial.Span()), vector(direction.Span()),
              vector(old_gradient.Span()), vector(step.Span()),
              vector(difference.Span()), options_, report, evaluate, [] {});
          if (report.output_valid) {
            if constexpr (Work::kPerturbationOrder > 2) {
              method.Update();
              method.CorrectionsInto(q, result.corrections_);
            } else {
              result.corrections_ = {T(accepted.reference), T{},
                                     accepted.energy - T(accepted.reference)};
            }
          }
          report.total_energy = std::real(accepted.energy);
          report.imaginary_energy = std::imag(accepted.energy);
          report.reference_energy = accepted.reference;
          report.gradient_norm = accepted.norm;
          report.primal_status = accepted.primal.status;
          report.adjoint_status = accepted.adjoint.status;
          report.primal_residual = accepted.primal.true_residual;
          report.adjoint_residual = accepted.adjoint.true_residual;
          report.hot_controlled_allocations =
              phase.Stats().allocations + method.Allocations() +
              physical.Allocations() - allocations;
        });
    report.external_payload_bytes = external.first;
    // BLAS/LAPACK workspace remains external even if the GTO provider is
    // bounded.
    report.unbounded_external = true;
    return result;
  }

 private:
  auto RunCollective(ExecutionContext& context, std::span<const T> initial,
                     DistributedOOMPResult<Reference, Work>* restart,
                     ScratchSession* scratch = nullptr) const
    requires kDistributed;
  Reference reference_;
  std::size_t frozen_core_;
  GtoBackend backend_;
  ExecutionPolicy execution_;
  OOMPOptions options_;
};

using OOMP2Options = OOMPOptions;
using OOMP2Report = OOMPReport;
template <class Reference, MP2Functional functional = MP2Functional::kRS>
using OOMP2Result =
    OOMPResult<Reference, MP2OrbitalWorkspace<Reference, functional>>;
template <class Reference, MP2Functional functional = MP2Functional::kRS>
using OOMP2Method =
    OOMPMethod<Reference, MP2OrbitalWorkspace<Reference, functional>>;

template <MP2Functional functional = MP2Functional::kRS, class Reference>
auto OO(const RestrictedMP2Method<Reference>& method) {
  return OOMP2Method<Reference, functional>(method);
}
template <MP2Functional functional = MP2Functional::kRS, class Reference>
auto OO(const SpinMP2Method<Reference>& method) {
  return OOMP2Method<Reference, functional>(method);
}

}  // namespace autoqc
#endif  // AUTOQC_MP_ORBITAL_HPP
