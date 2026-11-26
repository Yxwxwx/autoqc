#ifndef AUTOQC_CC_ORBITAL_HPP
#define AUTOQC_CC_ORBITAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "cc/cc.hpp"
#include "cc/response.hpp"
#include "utils/allocator.hpp"
#include "utils/linear_solver.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/symmetry.hpp"
#include "wick/oo.hpp"
#include "wick/orbital.hpp"
#include "wick/program.hpp"

namespace autoqc {

// Synchronous resident CCSD/CCD binding. Borrows physical fields; no
// SCF/canonical update is implicit. Both workspaces must survive the call and
// are not reentrant. Full native lowering buffers are explicitly
// prepared/charged.
template <class Reference, CCSinglesPolicy singles = CCSinglesPolicy::kKeep>
class CCSDOrbitalWorkspace {
  static_assert(singles == CCSinglesPolicy::kKeep ||
                singles == CCSinglesPolicy::kOmit);

 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  using Spec =
      std::conditional_t<singles == CCSinglesPolicy::kKeep, CCSpec<2>, CCDSpec>;
  using Physical = CorrelatedOrbitalWorkspace<Reference>;
  static constexpr CCSinglesPolicy kSinglesPolicy = singles;
  static constexpr std::size_t kChannels = Physical::kFockChannels;
  static constexpr std::size_t kSinglesBlocks =
      std::same_as<W, RohfWaveFunction> ? 3 : kChannels;
  static constexpr std::size_t kNativeBlocks = kChannels == 2 ? 5 : 2;
  static constexpr std::size_t kBlocks =
      std::same_as<W, RohfWaveFunction> ? 9 : kNativeBlocks;
  using Columns = std::array<std::span<const std::size_t>, kChannels>;

  explicit CCSDOrbitalWorkspace(Physical& physical, std::size_t frozen_core = 0,
                                const EinsumExecutionPolicy& execution = {})
      : physical_(physical),
        phase_(physical.ReferenceState().SCF().Molecule().GetAllocator(),
               physical.ReferenceState()
                   .SCF()
                   .Molecule()
                   .ResourceOwner()
                   ->AvailableBytes()),
        execution_(execution) {
    Initialize();
    const auto& scf = physical_.ReferenceState().SCF();
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      auto ordered = Allocate<std::size_t>(rank_);
      const auto [sizes, majority] = SelectPSACCSDColumns(
          scf.Occupations(0), scf.Occupations(1), frozen_core, ordered.Span());
      majority_ = majority;
      const auto [d, o, v] = sizes;
      const auto all = ordered.Span();
      SetColumns(0, all.first(d + o), all.subspan(d + o, v));
      SetColumns(1, all.first(d), all.subspan(d, o + v));
    } else {
      for (std::size_t s = 0; s < kChannels; ++s) {
        auto selected = Allocate<std::size_t>(rank_);
        const auto [o, v] = SelectCorrelatedColumns(
            scf.Occupations(s), frozen_core, selected.Span(),
            std::same_as<W, RhfWaveFunction> ? 2 : 1);
        SetColumns(s, selected.Span().first(o), selected.Span().subspan(o, v));
      }
    }
    Prepare();
  }
  // RO columns use effective spin0=majority, spin1=minority and consistent
  // shared D/O/V order. Other references use physical spin labels.
  CCSDOrbitalWorkspace(Physical& physical, const Columns& occupied,
                       const Columns& virtuals,
                       const EinsumExecutionPolicy& execution = {})
      : physical_(physical),
        phase_(physical.ReferenceState().SCF().Molecule().GetAllocator(),
               physical.ReferenceState()
                   .SCF()
                   .Molecule()
                   .ResourceOwner()
                   ->AvailableBytes()),
        execution_(execution) {
    Initialize();
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      auto ordered = Allocate<std::size_t>(rank_);
      majority_ =
          SelectPSACCSDColumns(physical_.ReferenceState().SCF().Occupations(0),
                               physical_.ReferenceState().SCF().Occupations(1),
                               0, ordered.Span())
              .second;
    }
    for (std::size_t s = 0; s < kChannels; ++s) {
      SetColumns(s, occupied[s], virtuals[s]);
    }
    Prepare();
  }
  CCSDOrbitalWorkspace(const CCSDOrbitalWorkspace&) = delete;
  CCSDOrbitalWorkspace& operator=(const CCSDOrbitalWorkspace&) = delete;
  CCSDOrbitalWorkspace(CCSDOrbitalWorkspace&&) = delete;
  CCSDOrbitalWorkspace& operator=(CCSDOrbitalWorkspace&&) = delete;
  ~CCSDOrbitalWorkspace() = default;

  std::size_t AmplitudeElements() const {
    return q_memory_.elements;
  }
  std::size_t FieldElements() const {
    return physical_.ValueElements();
  }
  std::size_t MajoritySpin() const {
    return majority_;
  }
  std::size_t Bytes() const {
    return ArraySizeAdd(sizeof(*this), phase_.Stats().live_bytes);
  }
  std::size_t Allocations() const {
    return phase_.Stats().allocations;
  }
  bool UsesSharedContractions() const noexcept {
    if constexpr (kSharedContractions) {
      return !std::holds_alternative<std::monostate>(shared_);
    }
    return false;
  }
  bool UsesFactoredContractions() const noexcept {
    if constexpr (kSharedContractions) {
      return std::holds_alternative<std::shared_ptr<FactoredWorkspace>>(
          shared_);
    }
    return false;
  }
  // Admit optional intermediates after the caller's results and solver scratch.
  void PrepareExecution() {
    CheckVersion();
    if constexpr (kSharedContractions) {
      if (UsesSharedContractions()) {
        return;
      }
      if (TryShared<RestrictedCCSDFactoredContractionData>()) {
        return;
      }
      (void)TryShared<RestrictedCCSDContractionData>();
    }
  }
  const Columns& Occupied() const& {
    return occupied_;
  }
  const Columns& Virtuals() const& {
    return virtuals_;
  }
  const Columns& Occupied() const&& = delete;
  const Columns& Virtuals() const&& = delete;
  NDArray<const T> Amplitude(std::span<const T> q, std::size_t block) const& {
    ArrayRequire(q.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    ArrayRequire(block < kBlocks, ArrayErrorCode::kBounds);
    return Compact(q, block);
  }
  NDArray<const T> Amplitude(std::span<const T>, std::size_t) const&& = delete;

  void Update() {
    physical_.ReferenceState().Validate();
    Parameters<false>(physical_.Values(), Group(0));
    revision_ = physical_.Revision();
    for (auto& block : domains_) {
      for (auto& space : block) {
        space.version = revision_;
      }
    }
  }
  T ValueResidualInto(std::span<const T> q, std::span<T> residual) {
    Check(q, {}, std::array{residual});
    ArrayRequire(residual.size() == AmplitudeElements(),
                 ArrayErrorCode::kShape);
    Expand(q, 0);
    if (!SharedValue(residual)) {
      const auto inputs = Inputs();
      Each([&]<std::size_t p>(auto& prepared) {
        auto& plan = *prepared;
        plan.Execute(inputs, Output<p>(), scratch_.Span());
      });
      Project(residual, 0);
    }
    return physical_.ReferenceEnergy(physical_.Values()) + Storage(kEnergy)[0];
  }
  T JvpInto(std::span<const T> q, std::span<const T> direction,
            std::span<const T> field_direction, std::span<T> residual) {
    Check(q, std::array{direction, field_direction}, std::array{residual});
    ArrayRequire(direction.size() == AmplitudeElements() &&
                     residual.size() == AmplitudeElements() &&
                     (field_direction.empty() ||
                      field_direction.size() == FieldElements()),
                 ArrayErrorCode::kShape);
    Expand(q, 0);
    if (field_direction.empty()) {
      Zero(Group(1));
    } else {
      Parameters<false>(field_direction, Group(1));
    }
    Expand(direction, 1);
    const auto inputs = Inputs();
    const auto directions = Ports<1, const T>();
    std::array<T, 1> energy{};
    Each([&]<std::size_t p>(auto& prepared) {
      auto& plan = *prepared;
      if constexpr (p == 0) {
        plan.JvpInto(inputs, directions, energy, scratch_.Span());
      } else {
        plan.JvpInto(inputs, directions, Native(p - 1, 1).Storage(),
                     scratch_.Span());
      }
    });
    Project(residual, 1);
    return energy[0] +
           (field_direction.empty()
                ? T{}
                : field_direction[physical_.ReferenceEnergyOffset()]);
  }
  // Real-inner-product adjoints add to caller buffers and preserve seeds.
  void VjpInto(std::span<const T> q, T energy_seed,
               std::span<const T> residual_seed, std::span<T> qbar,
               std::span<T> field_bar) {
    VjpBoundInto<true>(q, energy_seed, residual_seed, qbar, field_bar);
  }

 private:
  template <bool refresh, bool amplitudes_only = false>
  void VjpBoundInto(std::span<const T> q, T energy_seed,
                    std::span<const T> residual_seed, std::span<T> qbar,
                    std::span<T> field_bar) {
    Check(q, std::array{residual_seed}, std::array{qbar, field_bar});
    ArrayRequire(
        residual_seed.size() == AmplitudeElements() &&
            qbar.size() == AmplitudeElements() &&
            field_bar.size() == (amplitudes_only ? 0 : FieldElements()),
        ArrayErrorCode::kShape);
    if constexpr (refresh) {
      Expand(q, 0);
    }
    Zero(Group(2));
    for (std::size_t b = 0; b < kNativeBlocks; ++b) {
      Zero(Native(b, 2).Storage());
    }
    ProjectVjp(residual_seed);
    const auto inputs = Inputs();
    const auto bars = Ports<2, T>();
    const std::array<T, 1> seed{energy_seed};
    if (!SharedVjp<refresh, amplitudes_only>(energy_seed, bars)) {
      Each([&]<std::size_t p>(auto& prepared) {
        auto& plan = *prepared;
        if constexpr (p == 0) {
          plan.VjpInto(inputs, seed, bars, scratch_.Span());
        } else {
          plan.VjpInto(inputs, std::span<const T>(Native(p - 1, 2).Storage()),
                       bars, scratch_.Span());
        }
      });
    }
    ExpandVjp(q, qbar);
    if constexpr (!amplitudes_only) {
      Parameters<true>(field_bar, Group(2));
      field_bar[physical_.ReferenceEnergyOffset()] += energy_seed;
    }
  }

 public:
  std::size_t VjpJvpWorkspaceElements() {
    CheckVersion();
    const auto inputs = Inputs();
    std::size_t count = 0;
    Each([&]<std::size_t p>(auto& prepared) {
      count = std::max(count, prepared->VjpJvpWorkspaceElements(inputs));
    });
    (void)ArrayMultiply(count, sizeof(T));
    return count;
  }
  // Direction of the storage pullback, with independently changing E/R seeds.
  // Linear compact/PSA maps use their true adjoints in both derivative orders.
  void VjpJvpInto(std::span<const T> q, std::span<const T> direction,
                  std::span<const T> field_direction, T energy_seed,
                  T energy_seed_direction, std::span<const T> residual_seed,
                  std::span<const T> residual_seed_direction, std::span<T> qbar,
                  std::span<T> field_bar, std::span<T> scratch) {
    Check(q,
          std::array{direction, field_direction, residual_seed,
                     residual_seed_direction},
          std::array{qbar, field_bar, scratch});
    ArrayRequire(direction.size() == AmplitudeElements() &&
                     residual_seed.size() == AmplitudeElements() &&
                     residual_seed_direction.size() == AmplitudeElements() &&
                     qbar.size() == AmplitudeElements() &&
                     field_bar.size() == FieldElements() &&
                     (field_direction.empty() ||
                      field_direction.size() == FieldElements()),
                 ArrayErrorCode::kShape);
    ArrayRequire(scratch.size() >= VjpJvpWorkspaceElements(),
                 ArrayErrorCode::kWorkspace);
    Expand(q, 0);
    if (field_direction.empty()) {
      Zero(Group(1));
    } else {
      Parameters<false>(field_direction, Group(1));
    }
    Expand(direction, 1);
    Zero(Group(2));
    for (std::size_t b = 0; b < kNativeBlocks; ++b) {
      Zero(Native(b, 1).Storage());
      Zero(Native(b, 2).Storage());
    }
    ProjectVjp(residual_seed);
    ProjectVjp(residual_seed_direction, 1);
    const auto inputs = Inputs();
    const auto directions = Ports<1, const T>();
    const auto bars = Ports<2, T>();
    const std::array<T, 1> seed{energy_seed}, dseed{energy_seed_direction};
    Each([&]<std::size_t p>(auto& prepared) {
      if constexpr (p == 0) {
        prepared->VjpJvpInto(inputs, directions, seed, dseed, bars, scratch);
      } else {
        prepared->VjpJvpInto(
            inputs, directions, std::span<const T>(Native(p - 1, 2).Storage()),
            std::span<const T>(Native(p - 1, 1).Storage()), bars, scratch);
      }
    });
    ExpandVjp(q, qbar);
    Parameters<true>(field_bar, Group(2));
    field_bar[physical_.ReferenceEnergyOffset()] += energy_seed_direction;
  }

  // Diagonal Jacobi preconditioner only; all off-diagonal Fock terms remain
  // active in the generated residual. RO uses the mean of physical spin Focks.
  void GapsInto(std::span<double> gaps) const {
    CheckVersion();
    ArrayRequire(gaps.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    CheckOwned(std::as_bytes(gaps));
    ArrayRequire(!ArrayRangesOverlap(gaps.data(), gaps.size_bytes(),
                                     physical_.Values().data(),
                                     physical_.Values().size_bytes()),
                 ArrayErrorCode::kAliasing);
    const auto eps = [&](std::size_t spin, bool virtual_space,
                         std::size_t index) {
      const auto column =
          (virtual_space ? virtuals_[spin] : occupied_[spin])[index];
      return std::real(physical_.Fock(physical_.Values(), spin ^ majority_)
                           .At({column, column}));
    };
    const auto orbital = [&](std::size_t p) {
      const auto [d, o, v] = dov_;
      const auto col = p < d       ? occupied_[1][p]
                       : p < d + o ? occupied_[0][p]
                                   : virtuals_[0][p - d - o];
      return .5 *
             std::real(physical_.Fock(physical_.Values(), 0).At({col, col}) +
                       physical_.Fock(physical_.Values(), 1).At({col, col}));
    };
    const auto gap = [&](std::size_t b, std::size_t p) {
      const auto rank = compact_ranks_[b];
      const auto& shape = compact_shapes_[b];
      auto code = p;
      std::array<std::size_t, 4> at{};
      for (std::size_t a = rank; a-- > 0;) {
        at[a] = code % shape[a];
        code /= shape[a];
      }
      if constexpr (std::same_as<W, RohfWaveFunction>) {
        const auto [d, o, v] = dov_;
        if (b < 3) {
          return orbital((b == 1 ? d : d + o) + at[1]) -
                 orbital((b == 2 ? d : 0) + at[0]);
        }
        if (b == 3) {
          const auto pair =
              PairCoordinates(p, ArrayMultiply(d, v), PairKind::kSymmetric);
          return orbital(d + o + pair[0] % v) + orbital(d + o + pair[1] % v) -
                 orbital(pair[0] / v) - orbital(pair[1] / v);
        }
        if (b == 5 || b == 8) {
          const auto holes = PairCoordinates(at[0], b == 5 ? d : o,
                                             PairKind::kAntisymmetric),
                     particles = PairCoordinates(at[1], b == 5 ? o : v,
                                                 PairKind::kAntisymmetric);
          const auto h = b == 5 ? 0UZ : d, a = b == 5 ? d : d + o;
          return orbital(a + particles[0]) + orbital(a + particles[1]) -
                 orbital(h + holes[0]) - orbital(h + holes[1]);
        }
        return orbital(d + o + at[2]) + orbital((b == 6 ? d + o : d) + at[3]) -
               orbital((b >= 6 ? d : 0) + at[0]) - orbital(at[1]);
      } else {
        if (b < kChannels) {
          return eps(b, true, at[1]) - eps(b, false, at[0]);
        }
        const auto s = Spin(b, 0), t = Spin(b, 1);
        if constexpr (std::same_as<W, RhfWaveFunction>) {
          const auto nv = virtuals_[0].size();
          const auto pair = PairCoordinates(
              p, ArrayMultiply(occupied_[0].size(), nv), PairKind::kSymmetric);
          at = {pair[0] / nv, pair[1] / nv, pair[0] % nv, pair[1] % nv};
        } else if (kChannels != 2 || b != 3) {
          const auto holes = PairCoordinates(at[0], occupied_[s].size(),
                                             PairKind::kAntisymmetric),
                     particles = PairCoordinates(at[1], virtuals_[s].size(),
                                                 PairKind::kAntisymmetric);
          at = {holes[0], holes[1], particles[0], particles[1]};
        }
        return eps(s, true, at[2]) + eps(t, true, at[3]) -
               eps(s, false, at[0]) - eps(t, false, at[1]);
      }
    };
    // Check every denominator before exposing any output, without a temporary.
    for (std::size_t b = 0; b < kBlocks; ++b) {
      for (std::size_t p = 0; p < q_memory_.counts[b]; ++p) {
        const auto value = gap(b, p);
        ArrayRequire(std::isfinite(value) && value != 0,
                     ArrayErrorCode::kNumeric);
      }
    }
    for (std::size_t b = 0; b < kBlocks; ++b) {
      for (std::size_t p = 0; p < q_memory_.counts[b]; ++p) {
        gaps[q_memory_.offsets[b] + p] = gap(b, p);
      }
    }
  }
  std::size_t AdjointWorkspaceElements() const {
    return CCAdjointWorkspaceElements(*this);
  }
  // Implicit derivative of Re E at a verified R=0 root. q is immutable;
  // z is a finite initial guess and the solved storage adjoint; the full raw
  // physical-field gradient overwrites its caller buffer.
  // Krylov storage is separate. Failed numerical solves invalidate both
  // outputs.
  SolverReport AdjointInto(std::span<const T> q, std::span<T> z,
                           std::span<T> field_gradient,
                           const LinearSolverOptions& options,
                           SolverWorkspace<NDArraySpace<T>>& krylov,
                           std::span<T> scratch,
                           double primal_tolerance = 1e-10) {
    return WithVjp(q, [&](auto&&... pullbacks) {
      return CCAdjointInto<T>(
          *this, q, z, field_gradient, physical_.Values(), options, krylov,
          scratch, primal_tolerance,
          [&](const auto& writes, auto backing) {
            Check(q, {}, writes);
            CheckOwned(backing);
          },
          pullbacks...);
    });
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
    return CorrelatedResponseInto<T, CorrelatedAdjointPreconditioning::kGaps>(
        *this, q, z, field_direction, direction, z_direction, field_gradient,
        field_gradient_direction, physical_.Values(), options, krylov, scratch,
        root_tolerance,
        [&](const auto& reads, const auto& writes, auto backing) {
          Check(q, reads, writes);
          CheckOwned(backing);
        });
  }

 private:
  static constexpr std::size_t kParameters = kChannels == 2 ? 56 : 20;
  static constexpr std::size_t kPorts = kParameters + kNativeBlocks;
  static constexpr std::size_t kEnergy = 3 * kPorts + 3 * kNativeBlocks;
  using E =
      std::conditional_t<singles == CCSinglesPolicy::kKeep,
                         std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                            RestrictedCCSDEnergyPlan<T>,
                                            CanonicalCCSDEnergyPlan<T>>,
                         std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                            RestrictedCCDEnergyPlan<T>,
                                            CanonicalCCDEnergyPlan<T>>>;
  using S =
      std::conditional_t<singles == CCSinglesPolicy::kKeep,
                         std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                            RestrictedCCSDSinglesPlan<T>,
                                            CanonicalCCSDSinglesPlan<T>>,
                         std::nullptr_t>;
  using D =
      std::conditional_t<singles == CCSinglesPolicy::kKeep,
                         std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                            RestrictedCCSDDoublesPlan<T>,
                                            CanonicalCCSDDoublesPlan<T>>,
                         std::conditional_t<std::same_as<W, RhfWaveFunction>,
                                            RestrictedCCDDoublesPlan<T>,
                                            CanonicalCCDDoublesPlan<T>>>;
  using Plans = std::conditional_t<
      kChannels == 2,
      std::tuple<
          std::optional<std::conditional_t<singles == CCSinglesPolicy::kKeep,
                                           UnrestrictedCCSDEnergyPlan<T>,
                                           UnrestrictedCCDEnergyPlan<T>>>,
          std::optional<std::conditional_t<singles == CCSinglesPolicy::kKeep,
                                           UnrestrictedCCSDSinglesAlphaPlan<T>,
                                           std::nullptr_t>>,
          std::optional<std::conditional_t<singles == CCSinglesPolicy::kKeep,
                                           UnrestrictedCCSDSinglesBetaPlan<T>,
                                           std::nullptr_t>>,
          std::optional<std::conditional_t<singles == CCSinglesPolicy::kKeep,
                                           UnrestrictedCCSDDoublesAAPlan<T>,
                                           UnrestrictedCCDDoublesAAPlan<T>>>,
          std::optional<std::conditional_t<singles == CCSinglesPolicy::kKeep,
                                           UnrestrictedCCSDDoublesABPlan<T>,
                                           UnrestrictedCCDDoublesABPlan<T>>>,
          std::optional<std::conditional_t<singles == CCSinglesPolicy::kKeep,
                                           UnrestrictedCCSDDoublesBBPlan<T>,
                                           UnrestrictedCCDDoublesBBPlan<T>>>>,
      std::tuple<std::optional<E>, std::optional<S>, std::optional<D>>>;
  template <class F>
  void Each(F&& fn) {
    [&]<std::size_t... p>(std::index_sequence<p...>) {
      (
          [&] {
            if constexpr (singles == CCSinglesPolicy::kKeep || p == 0 ||
                          p > kChannels) {
              fn.template operator()<p>(std::get<p>(plans_));
            }
          }(),
          ...);
    }(std::make_index_sequence<kNativeBlocks + 1>{});
  }
  template <class U>
  Buffer<U> Allocate(std::size_t n) {
    auto result = Buffer<U>::Create(phase_.GetAllocator(), n);
    if (!result) {
      throw std::bad_alloc();
    }
    return std::move(result).Value();
  }
  template <class Data>
  bool TryShared() {
    using Program = WickContractionWorkspace<T, Data>;
    const auto inputs = Inputs();
    const auto leaves = [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array{inputs[Data::bindings[p]]...};
    }(std::make_index_sequence<Data::kLeaves>{});
    constexpr auto mode = WickContractionMode::kDerivative;
    try {
      const auto count = Program::ValueElements(leaves, mode);
      const auto lower_bound = ArraySizeAdd(
          sizeof(Program),
          ArrayMultiply(ArraySizeAdd(count, Program::ShadowElements(leaves)),
                        sizeof(T)));
      // Reject known unaffordable banks before touching their pages. Metadata
      // and derivative scratch are admitted from their actual prepared sizes.
      if (lower_bound > phase_.AvailableBytes()) {
        return false;
      }
      auto values = Allocate<T>(count);
      auto shared = std::allocate_shared<Program>(
          ResourceAllocator<Program>(phase_.GetAllocator()),
          phase_.GetAllocator(), leaves, values.Span(), phase_.Limit(),
          execution_, mode, WickSampleLayout::kJointExchange);
      auto derivatives = Allocate<T>(ArraySizeAdd(
          shared->ShadowElements(), shared->DerivativeWorkspaceElements()));
      shared_values_ = std::move(values);
      shared_derivatives_ = std::move(derivatives);
      shared_.template emplace<std::shared_ptr<Program>>(std::move(shared));
      return true;
    } catch (const std::bad_alloc&) {
      return false;
    } catch (const ArrayError& error) {
      if (error.Code() != ArrayErrorCode::kWorkspace) {
        throw;
      }
      return false;
    }
  }
  template <class F>
  bool WithShared(F&& fn) const {
    if constexpr (kSharedContractions) {
      if (const auto* work =
              std::get_if<std::shared_ptr<FactoredWorkspace>>(&shared_)) {
        fn.template operator()<RestrictedCCSDFactoredContractionData>(**work);
        return true;
      }
      if (const auto* work =
              std::get_if<std::shared_ptr<SharedWorkspace>>(&shared_)) {
        fn.template operator()<RestrictedCCSDContractionData>(**work);
        return true;
      }
    }
    return false;
  }
  template <class Program>
  std::span<T> SharedScratch(const Program& program) {
    return shared_derivatives_.Span().subspan(program.ShadowElements());
  }
  bool SharedValue(std::span<T> residual) {
    return WithShared([&]<class>(auto& work) {
      if (work.CanSampleExcitations()) {
        const std::array outputs{Storage(kEnergy),
                                 Compact(residual, 0).Storage(),
                                 Compact(residual, 1).Storage()};
        work.ExecuteExcitationSamplesInto(outputs, SharedScratch(work));
        return;
      }
      work.Execute(SharedScratch(work));
      Each([&]<std::size_t p>(auto&) {
        PackRangeInto(work.Output(p), 0, Output<p>().Storage());
      });
      Project(residual, 0);
    });
  }
  // The solver verifies R(q) first, retaining the fixed point for every VJP.
  template <class F>
  decltype(auto) WithVjp(std::span<const T> q, F&& solve) {
    if constexpr (kSharedContractions) {
      if (UsesSharedContractions()) {
        return std::forward<F>(solve)(
            [&](T energy, std::span<const T> seed, std::span<T> bar,
                std::span<T> fields) {
              VjpBoundInto<false>(q, energy, seed, bar, fields);
            },
            [&](T energy, std::span<const T> seed, std::span<T> bar) {
              VjpBoundInto<false, true>(q, energy, seed, bar, {});
            });
      }
    }
    return std::forward<F>(solve)(
        [&](T energy, std::span<const T> seed, std::span<T> bar,
            std::span<T> fields) { VjpInto(q, energy, seed, bar, fields); });
  }
  template <bool refresh, bool amplitudes_only = false>
  bool SharedVjp(T energy_seed, const std::array<std::span<T>, kPorts>& bars) {
    return WithShared([&]<class Data>(auto& work) {
      if constexpr (refresh) {
        work.ExecuteDerivativeValues(SharedScratch(work));
      }
      const auto bank = shared_derivatives_.Span().first(work.ShadowElements());
      Zero(bank);
      Each([&]<std::size_t p>(auto&) {
        const auto target = work.Shadow(bank, Data::outputs[p]);
        if constexpr (p == 0) {
          target[0] = energy_seed;
        } else {
          std::ranges::copy(Native(p - 1, 2).Storage(), target.begin());
        }
      });
      if constexpr (amplitudes_only) {
        constexpr auto active = [] {
          std::array<bool, Data::kLeaves> leaves{};
          for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
            leaves[leaf] = Data::bindings[leaf] >= kParameters;
          }
          return leaves;
        }();
        work.template VjpInto<active>(bank, SharedScratch(work));
      } else {
        work.VjpInto(bank, SharedScratch(work));
      }
      for (std::size_t leaf = 0; leaf < Data::kLeaves; ++leaf) {
        if constexpr (amplitudes_only) {
          if (Data::bindings[leaf] < kParameters) {
            continue;
          }
        }
        const auto from = work.Shadow(bank, leaf);
        const auto to = bars[Data::bindings[leaf]];
        for (std::size_t p = 0; p < to.size(); ++p) {
          to[p] += from[p];
        }
      }
    });
  }
  static void Zero(std::span<T> x) {
    std::fill(x.begin(), x.end(), T{});
  }
  void Initialize() {
    physical_.ReferenceState().Validate();
    rank_ = physical_.ReferenceState().SCF().Report().rank;
    columns_ = Allocate<std::size_t>(ArrayMultiply(2 * kChannels, rank_));
  }
  void SetColumns(std::size_t s, std::span<const std::size_t> o,
                  std::span<const std::size_t> v) {
    ArrayRequire(o.size() <= rank_ && v.size() <= rank_,
                 ArrayErrorCode::kShape);
    auto target = columns_.Span().subspan(2 * s * rank_, 2 * rank_);
    std::ranges::copy(o, target.begin());
    std::ranges::copy(v, target.begin() + rank_);
    occupied_[s] = target.first(o.size());
    virtuals_[s] = target.subspan(rank_, v.size());
  }
  static std::array<std::size_t, 3> Port(std::size_t slot) {
    if constexpr (kChannels == 2) {
      return kUnrestrictedCCSDSlots[slot];
    } else {
      if (slot < 20) {
        return {slot < 4 ? 2UZ : 4UZ, slot < 4 ? slot : slot - 4, 0};
      }
      return {slot == 20 ? 2UZ : 4UZ, slot == 20 ? 2UZ : 12UZ, 0};
    }
  }
  static std::size_t Spin(std::size_t b, std::size_t axis) {
    const auto description = Port(kParameters + b);
    return (description[2] >> axis) & 1UZ;
  }
  void Prepare() {
    const auto& scf = physical_.ReferenceState().SCF();
    for (std::size_t s = 0; s < kChannels; ++s) {
      for (std::size_t d = 0; d < 2; ++d) {
        const auto cols = d ? virtuals_[s] : occupied_[s];
        for (std::size_t i = 0; i < cols.size(); ++i) {
          ArrayRequire(cols[i] < rank_ &&
                           (d ? scf.Occupations(s ^ majority_)[cols[i]] == 0
                              : scf.Occupations(s ^ majority_)[cols[i]] > 0),
                       ArrayErrorCode::kLayout);
          ArrayRequire(std::find(cols.begin(), cols.begin() + i, cols[i]) ==
                           cols.begin() + i,
                       ArrayErrorCode::kLayout);
        }
      }
    }
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      const auto d = occupied_[1].size(), oa = occupied_[0].size(),
                 v = virtuals_[0].size();
      ArrayRequire(oa >= d && virtuals_[1].size() == ArraySizeAdd(oa - d, v),
                   ArrayErrorCode::kLayout);
      const auto o = oa - d;
      ArrayRequire(
          std::ranges::equal(occupied_[0].first(d), occupied_[1]) &&
              std::ranges::equal(occupied_[0].subspan(d),
                                 virtuals_[1].first(o)) &&
              std::ranges::equal(virtuals_[0], virtuals_[1].subspan(o)),
          ArrayErrorCode::kLayout);
      dov_ = {d, o, v};
    }
    for (std::size_t slot = 0; slot < kPorts; ++slot) {
      const auto [arity, mask, spins] = Port(slot);
      ranks_[slot] = arity;
      for (std::size_t a = 0; a < arity; ++a) {
        const auto s = (spins >> a) & 1UZ;
        shapes_[slot][a] =
            ((mask >> a) & 1UZ) ? virtuals_[s].size() : occupied_[s].size();
      }
      ContiguousStrides(std::span(shapes_[slot]).first(arity),
                        std::span(strides_[slot]).first(arity));
    }
    for (std::size_t group = 0; group < 3; ++group) {
      for (std::size_t slot = 0; slot < kPorts; ++slot) {
        memory_.Add(Shape(slot));
      }
    }
    for (std::size_t group = 0; group < 3; ++group) {
      for (std::size_t b = 0; b < kNativeBlocks; ++b) {
        memory_.Add(Shape(kParameters + b));
      }
    }
    memory_.Add(std::array{1UZ});
    data_ = Allocate<T>(memory_.elements);
    Zero(data_.Span());
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      compact_shapes_ = PSACCSDStorageShapes(dov_[0], dov_[1], dov_[2]);
      for (std::size_t b = 0; b < kBlocks; ++b) {
        compact_ranks_[b] = PSACCSDStorageRank(static_cast<PSACCSDTensor>(b));
      }
    } else {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        compact_shapes_[b] = shapes_[kParameters + b];
        const auto no = compact_shapes_[b][0],
                   nv = compact_shapes_[b][b < kChannels ? 1 : 2];
        compact_ranks_[b] = ranks_[kParameters + b];
        if (b >= kChannels) {
          if constexpr (std::same_as<W, RhfWaveFunction>) {
            compact_shapes_[b] = {
                PairCount(ArrayMultiply(no, nv), PairKind::kSymmetric)};
            compact_ranks_[b] = 1;
          } else if (kChannels != 2 || b != 3) {
            compact_shapes_[b] = {PairCount(no, PairKind::kAntisymmetric),
                                  PairCount(nv, PairKind::kAntisymmetric)};
            compact_ranks_[b] = 2;
          }
        }
      }
    }
    for (std::size_t b = 0; b < kBlocks; ++b) {
      const auto rank = compact_ranks_[b];
      if constexpr (singles == CCSinglesPolicy::kOmit) {
        if (b < kSinglesBlocks) {
          compact_shapes_[b][0] = 0;
        }
      }
      const auto shape = std::span(compact_shapes_[b]).first(rank);
      q_memory_.Add(shape, alignof(T));
      ContiguousStrides(shape, std::span(compact_strides_[b]).first(rank));
      if constexpr (!std::same_as<W, RohfWaveFunction>) {
        const auto arity = ranks_[kParameters + b];
        for (std::size_t a = 0; a < arity; ++a) {
          const auto s = Spin(b, a);
          const bool v = a >= arity / 2;
          const auto selected = v ? virtuals_[s] : occupied_[s];
          BasisHash hash;
          hash.Text("autoqc-ccsd-selected-space-v1");
          for (auto byte : scf.Identity()) {
            hash.Byte(byte);
          }
          hash.Word(s);
          hash.Word(v);
          hash.Word(selected.size());
          for (auto p : selected) {
            hash.Word(p);
          }
          const auto digest = hash.Finish();
          std::uint64_t identity = 0;
          for (std::size_t k = 0; k < 8; ++k) {
            identity = (identity << 8) | digest[k];
          }
          domains_[b][a] = {identity ? identity : 1, 1, selected.size()};
        }
      }
    }
    Update();
    const auto inputs = Inputs();
    Each([&]<std::size_t p>(auto& plan) {
      plan.emplace(phase_.GetAllocator(), inputs, Output<p>(), kMaxAllocation,
                   execution_);
    });
    if constexpr (std::same_as<W, RohfWaveFunction> &&
                  singles == CCSinglesPolicy::kOmit) {
      const auto [d, o, v] = dov_;
      omitted_singles_ = Allocate<T>(ArrayMultiply(
          2, ArraySizeAdd(
                 ArrayMultiply(d, v),
                 ArraySizeAdd(ArrayMultiply(d, o), ArrayMultiply(o, v)))));
      Zero(omitted_singles_.Span());
    }
    std::size_t count = 0;
    Each([&]<std::size_t p>(auto& prepared) {
      auto& plan = *prepared;
      count = std::max({count, plan.WorkspaceElements(),
                        plan.JvpWorkspaceElements(inputs),
                        plan.VjpWorkspaceElements(inputs)});
    });
    scratch_ = Allocate<T>(count);
  }
  template <bool reverse, class U>
  void Parameters(std::span<U> fields, std::span<T> local) {
    if constexpr (!reverse) {
      Zero(local);
    }
    const auto visit = [&](auto view, const auto& at, std::size_t target,
                           int sign = 1) {
      const auto source = static_cast<std::size_t>(view.data() - fields.data() +
                                                   view.Offset(at));
      if constexpr (reverse) {
        fields[source] += sign == 1 ? local[target] : -local[target];
      } else {
        local[target] += sign == 1 ? fields[source] : -fields[source];
      }
    };
    for (std::size_t slot = 0; slot < kParameters; ++slot) {
      const auto [arity, mask, spins] = Port(slot);
      const auto shape = Shape(slot);
      const auto count = memory_.counts[slot];
      for (std::size_t n = 0; n < count; ++n) {
        auto number = n;
        std::array<std::size_t, 4> at{};
        for (std::size_t a = arity; a-- > 0;) {
          const auto s = (spins >> a) & 1UZ;
          const auto selected =
              ((mask >> a) & 1UZ) ? virtuals_[s] : occupied_[s];
          at[a] = selected[number % shape[a]];
          number /= shape[a];
        }
        const auto target = memory_.offsets[slot] + n;
        if (arity == 2) {
          const auto s = (spins & 1UZ) ^ majority_;
          visit(physical_.Fock(fields, s), std::array{at[0], at[1]}, target);
        } else {
          const auto block =
              Physical::kCoulombBlocks == 3 ? (slot - 8) / 16 : 0;
          const auto g = physical_.Coulomb(fields, block);
          if constexpr (std::same_as<W, GhfWaveFunction>) {
            if (at[0] == at[1] || at[2] == at[3]) {
              continue;
            }
            visit(g, std::array{at[0], at[2], at[1], at[3]}, target);
            visit(g, std::array{at[0], at[3], at[1], at[2]}, target, -1);
          } else {
            visit(g, at, target);
          }
        }
      }
    }
  }
  std::span<const std::size_t> Shape(std::size_t slot) const {
    return std::span(shapes_[slot]).first(ranks_[slot]);
  }
  std::span<T> Storage(std::size_t slot) {
    return memory_.Bind(data_.Span(), slot);
  }
  std::span<T> Group(std::size_t g) {
    return data_.Span().subspan(
        memory_.offsets[g * kPorts],
        memory_.offsets[(g + 1) * kPorts] - memory_.offsets[g * kPorts]);
  }
  NDArray<T> Input(std::size_t slot, std::size_t group = 0) {
    return {Storage(group * kPorts + slot), Shape(slot),
            std::span(strides_[slot]).first(ranks_[slot])};
  }
  NDArray<T> Native(std::size_t b, std::size_t group) {
    const auto slot = kParameters + b;
    return {Storage(3 * kPorts + group * kNativeBlocks + b), Shape(slot),
            std::span(strides_[slot]).first(ranks_[slot])};
  }
  template <std::size_t p>
  NDArray<T> Output() {
    if constexpr (p == 0) {
      return {Storage(kEnergy), {}, {}};
    } else {
      return Native(p - 1, 0);
    }
  }
  auto Inputs() {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array{Input(p).AsConst()...};
    }(std::make_index_sequence<kPorts>{});
  }
  template <std::size_t group, class U>
  auto Ports() {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array<std::span<U>, kPorts>{Input(p, group).Storage()...};
    }(std::make_index_sequence<kPorts>{});
  }
  template <class U>
  auto Compact(std::span<U> q, std::size_t b) const {
    return NDArray<U>(q.subspan(q_memory_.offsets[b], q_memory_.counts[b]),
                      std::span(compact_shapes_[b]).first(compact_ranks_[b]),
                      std::span(compact_strides_[b]).first(compact_ranks_[b]));
  }
  static ArraySymmetry Symmetry(std::size_t b) {
    if (b < kChannels || (kChannels == 2 && b == 3)) {
      return ArraySymmetry::kNone;
    }
    if constexpr (std::same_as<W, RhfWaveFunction>) {
      return ArraySymmetry::kJointExchange;
    } else {
      return ArraySymmetry::kAntisymmetricPairs;
    }
  }
  template <class U>
  auto Symmetric(NDArray<U> values, std::size_t b, bool packed) {
    auto layout = SymmetryLayout::kDense;
    if (packed && Symmetry(b) != ArraySymmetry::kNone) {
      layout = std::same_as<W, RhfWaveFunction>
                   ? SymmetryLayout::kCompositeTriangle
                   : SymmetryLayout::kPairs;
    }
    return SymmetryView<U>::Trusted(
        values, std::span(domains_[b]).first(ranks_[kParameters + b]),
        Symmetry(b), layout);
  }
  template <class U>
  auto CompactViews(std::span<U> data) const {
    return [&]<std::size_t... b>(std::index_sequence<b...>) {
      return std::array{Compact(data, b)...};
    }(std::make_index_sequence<kBlocks>{});
  }
  template <class U, class F>
  void WithCompactViews(std::span<U> q, F&& fn) {
    auto views = CompactViews(q);
    if constexpr (std::same_as<W, RohfWaveFunction> &&
                  singles == CCSinglesPolicy::kOmit) {
      const auto shapes = PSACCSDStorageShapes(dov_[0], dov_[1], dov_[2]);
      const auto half = omitted_singles_.Size() / 2;
      auto storage =
          omitted_singles_.Span().subspan(std::is_const_v<U> ? 0 : half, half);
      if constexpr (!std::is_const_v<U>) {
        Zero(storage);
      }
      std::size_t offset = 0;
      for (std::size_t b = 0; b < kSinglesBlocks; ++b) {
        const auto n = ArrayMultiply(shapes[b][0], shapes[b][1]);
        views[b] = NDArray<U>(storage.subspan(offset, n),
                              std::span(shapes[b]).first(2),
                              std::span(compact_strides_[b]).first(2));
        offset += n;
      }
      // The legacy PSA maps see full-shaped zero/sink singles, never T1/z1
      // unknowns.
      fn(views);
    } else {
      fn(views);
    }
  }
  template <bool inputs>
  auto NativeViews(std::size_t group) {
    return [&]<std::size_t... b>(std::index_sequence<b...>) {
      return std::array{([&] {
        if constexpr (inputs) {
          return Input(kParameters + b, group);
        } else {
          return Native(b, group);
        }
      }())...};
    }(std::make_index_sequence<kNativeBlocks>{});
  }
  template <std::size_t n>
  static auto ReadOnly(const std::array<NDArray<T>, n>& data) {
    return [&]<std::size_t... p>(std::index_sequence<p...>) {
      return std::array{data[p].AsConst()...};
    }(std::make_index_sequence<n>{});
  }
  void Expand(std::span<const T> q, std::size_t group) {
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      WithCompactViews(q, [&](const auto& views) {
        ExpandPSACCSDInto(views, NativeViews<true>(group));
      });
    } else {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        if (singles == CCSinglesPolicy::kOmit && b < kSinglesBlocks) {
          Zero(Input(kParameters + b, group).Storage());
        } else {
          ConvertSymmetryInto(
              Symmetric(Compact(q, b), b, true),
              Symmetric(Input(kParameters + b, group), b, false));
        }
      }
    }
  }
  void Project(std::span<T> r, std::size_t group) {
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      WithCompactViews(r, [&](const auto& views) {
        ProjectPSACCSDInto(ReadOnly(NativeViews<false>(group)), views);
      });
    } else {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        if (singles == CCSinglesPolicy::kKeep || b >= kSinglesBlocks) {
          ConvertSymmetryInto(Symmetric(Native(b, group).AsConst(), b, false),
                              Symmetric(Compact(r, b), b, true));
        }
      }
    }
  }
  void ProjectVjp(std::span<const T> rseed, std::size_t group = 2) {
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      const auto native = NativeViews<false>(group);
      const auto bars = [&]<std::size_t... b>(std::index_sequence<b...>) {
        return std::array{native[b].Storage()...};
      }(std::make_index_sequence<kNativeBlocks>{});
      WithCompactViews(rseed, [&](const auto& views) {
        ProjectPSACCSDVjpInto(ReadOnly(NativeViews<false>(0)), views, bars);
      });
    } else {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        if (singles == CCSinglesPolicy::kKeep || b >= kSinglesBlocks) {
          ConvertSymmetryVjpInto(Symmetric(Native(b, 0).AsConst(), b, false),
                                 Symmetric(Compact(rseed, b), b, true),
                                 Compact(rseed, b).Storage(),
                                 Native(b, group).Storage());
        }
      }
    }
  }
  void ExpandVjp(std::span<const T> q, std::span<T> qbar) {
    const auto native = NativeViews<true>(2);
    if constexpr (std::same_as<W, RohfWaveFunction>) {
      WithCompactViews(q, [&](const auto& values) {
        WithCompactViews(qbar, [&](const auto& adjoints) {
          const auto bars = [&]<std::size_t... b>(std::index_sequence<b...>) {
            return std::array{adjoints[b].Storage()...};
          }(std::make_index_sequence<kBlocks>{});
          ExpandPSACCSDVjpInto(values, ReadOnly(native), bars);
        });
      });
    } else {
      for (std::size_t b = 0; b < kBlocks; ++b) {
        if (singles == CCSinglesPolicy::kKeep || b >= kSinglesBlocks) {
          ConvertSymmetryVjpInto(
              Symmetric(Compact(q, b), b, true),
              Symmetric(Input(kParameters + b).AsConst(), b, false),
              std::span<const T>(native[b].Storage()),
              Compact(qbar, b).Storage());
        }
      }
    }
  }
  void CheckVersion() const {
    physical_.ReferenceState().Validate();
    ArrayRequire(revision_ == physical_.Revision(), ArrayErrorCode::kLayout);
  }
  void CheckOwned(std::span<const std::byte> storage) const {
    (void)WithShared(
        [&]<class>(const auto& work) { work.CheckExternalBacking(storage); });
    for (const auto region :
         {std::pair<const void*, std::size_t>{this, sizeof(*this)},
          {columns_.Span().data(), columns_.Bytes()},
          {data_.Span().data(), data_.Bytes()},
          {omitted_singles_.Span().data(), omitted_singles_.Bytes()},
          {shared_values_.Span().data(), shared_values_.Bytes()},
          {shared_derivatives_.Span().data(), shared_derivatives_.Bytes()},
          {scratch_.Span().data(), scratch_.Bytes()}}) {
      ArrayRequire(!ArrayRangesOverlap(storage.data(), storage.size_bytes(),
                                       region.first, region.second),
                   ArrayErrorCode::kAliasing);
    }
  }
  void Check(std::span<const T> q, std::span<const std::span<const T>> reads,
             std::span<const std::span<T>> writes) const {
    CheckVersion();
    ArrayRequire(q.size() == AmplitudeElements(), ArrayErrorCode::kShape);
    const auto overlap = [](auto span, const void* p, std::size_t n) {
      ArrayRequire(!ArrayRangesOverlap(span.data(), span.size_bytes(), p, n),
                   ArrayErrorCode::kAliasing);
    };
    const auto own = [&](auto x) { CheckOwned(std::as_bytes(x)); };
    own(q);
    for (auto r : reads) {
      own(r);
    }
    for (std::size_t i = 0; i < writes.size(); ++i) {
      const auto w = writes[i];
      own(w);
      overlap(w, physical_.Values().data(), physical_.Values().size_bytes());
      overlap(w, reads.data(), reads.size_bytes());
      overlap(w, writes.data(), writes.size_bytes());
      overlap(w, q.data(), q.size_bytes());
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
  std::size_t rank_ = 0, majority_ = 0, revision_ = 0;
  Buffer<std::size_t> columns_;
  Columns occupied_{}, virtuals_{};
  std::array<std::size_t, 3> dov_{};
  std::array<std::array<std::size_t, 4>, kPorts> shapes_{};
  std::array<std::array<std::ptrdiff_t, 4>, kPorts> strides_{};
  std::array<std::size_t, kPorts> ranks_{};
  std::array<std::array<std::size_t, 4>, kBlocks> compact_shapes_{};
  std::array<std::array<std::ptrdiff_t, 4>, kBlocks> compact_strides_{};
  std::array<std::size_t, kBlocks> compact_ranks_{};
  std::array<std::array<IndexSpace, 4>, kBlocks> domains_{};
  TensorMemoryPlan<T, kBlocks> q_memory_;
  TensorMemoryPlan<T, kEnergy + 1> memory_;
  Buffer<T> data_, omitted_singles_;
  Plans plans_;
  Buffer<T> scratch_;
  static constexpr bool kSharedContractions =
      std::same_as<W, RhfWaveFunction> && std::same_as<T, double> &&
      singles == CCSinglesPolicy::kKeep;
  using SharedWorkspace =
      WickContractionWorkspace<T, RestrictedCCSDContractionData>;
  using FactoredWorkspace =
      WickContractionWorkspace<T, RestrictedCCSDFactoredContractionData>;
  using SharedBinding = std::conditional_t<
      kSharedContractions,
      std::variant<std::monostate, std::shared_ptr<SharedWorkspace>,
                   std::shared_ptr<FactoredWorkspace>>,
      std::shared_ptr<SharedWorkspace>>;
  Buffer<T> shared_values_, shared_derivatives_;
  SharedBinding shared_;
};

struct OOCCSDOptions {
  double gradient_tolerance = 1e-6, max_step = .15, armijo = 1e-4;
  double max_root_step = .5;
  std::size_t max_iterations = 50, history = 8, line_search_steps = 16;
  std::size_t newton_iterations = 8;
  CCSDOptions primal = [] {
    CCSDOptions options;
    options.energy_tolerance = 1e-13;
    options.residual_tolerance = 1e-12;
    return options;
  }();
  LinearSolverOptions adjoint = [] {
    LinearSolverOptions options;
    options.max_iterations = 512;
    options.tolerance.absolute = options.tolerance.relative = 1e-13;
    return options;
  }();
  void Validate() const {
    primal.Validate();
    adjoint.Validate();
    ArrayRequire(std::isfinite(gradient_tolerance) && gradient_tolerance > 0 &&
                     std::isfinite(max_step) && max_step > 0 &&
                     std::isfinite(armijo) && armijo > 0 && armijo < 1 &&
                     std::isfinite(max_root_step) && max_root_step > 0 &&
                     history > 0 && line_search_steps > 0,
                 ArrayErrorCode::kNumeric);
  }
};
struct OOCCSDReport {
  CCSinglesPolicy singles_policy = CCSinglesPolicy::kKeep;
  SolverStatus status = SolverStatus::kPartial,
               primal_status = SolverStatus::kPartial,
               adjoint_status = SolverStatus::kPartial;
  double initial_energy = 0, total_energy = 0, reference_energy = 0,
         imaginary_energy = 0, gradient_norm = 0, primal_residual = 0,
         adjoint_residual = 0;
  std::size_t iterations = 0, evaluations = 0, backtracks = 0,
              inner_failures = 0, bfgs_updates = 0, bfgs_restarts = 0,
              frozen_core = 0, root_rejections = 0, primal_iterations = 0,
              adjoint_matvecs = 0, primal_newton_steps = 0,
              primal_newton_matvecs = 0, orbital_hessian_matvecs = 0;
  std::array<std::size_t, 2> coordinates{};
  std::size_t result_bytes = 0, resident_allocation_bytes = 0,
              fixed_metadata_bytes = 0, external_payload_bytes = 0,
              hot_controlled_allocations = 0;
  std::size_t root_spill_bytes = 0, root_reload_bytes = 0;
  bool output_valid = false, unbounded_external = true;
};

template <class Reference, std::size_t excitation_rank = 2>
class DistributedOOCCSDResult;

template <class Reference, CCSinglesPolicy singles = CCSinglesPolicy::kKeep,
          class Workspace = CCSDOrbitalWorkspace<Reference, singles>>
class OOCCSDResult : public CorrelatedOrbitalResult<Reference, OOCCSDReport> {
 public:
  using Base = CorrelatedOrbitalResult<Reference, OOCCSDReport>;
  using T = Reference::Scalar;
  using Work = Workspace;
  static constexpr auto kBlocks = Work::kBlocks, kChannels = Work::kChannels;
  OOCCSDResult(const OOCCSDResult&) = delete;
  OOCCSDResult& operator=(const OOCCSDResult&) = delete;
  OOCCSDResult(OOCCSDResult&&) = default;
  OOCCSDResult& operator=(OOCCSDResult&&) = delete;
  ~OOCCSDResult() = default;
  NDArray<const T> Amplitude(std::size_t block) const& {
    return Block(this->amplitudes_, block);
  }
  NDArray<const T> Amplitude(std::size_t) const&& = delete;
  NDArray<const T> Adjoint(std::size_t block) const& {
    return Block(this->lambda_, block);
  }
  NDArray<const T> Adjoint(std::size_t) const&& = delete;
  std::span<const std::size_t> Occupied(std::size_t channel = 0) const& {
    ArrayRequire(channel < kChannels, ArrayErrorCode::kBounds);
    return columns_.Span().subspan(2 * channel * rank_, occupied_[channel]);
  }
  std::span<const std::size_t> Occupied(std::size_t = 0) const&& = delete;
  std::span<const std::size_t> Virtuals(std::size_t channel = 0) const& {
    ArrayRequire(channel < kChannels, ArrayErrorCode::kBounds);
    return columns_.Span().subspan((2 * channel + 1) * rank_,
                                   virtuals_[channel]);
  }
  std::span<const std::size_t> Virtuals(std::size_t = 0) const&& = delete;
  std::size_t MajoritySpin() const {
    return majority_;
  }

 private:
  template <class, CCSinglesPolicy, class>
  friend class OOCCSDMethod;
  explicit OOCCSDResult(Reference reference) : Base(std::move(reference)) {}
  NDArray<const T> Block(const Buffer<T>& values, std::size_t b) const {
    ArrayRequire(this->report_.output_valid, ArrayErrorCode::kNumeric);
    ArrayRequire(b < kBlocks, ArrayErrorCode::kBounds);
    return {values.Span().subspan(block_offsets_[b], counts_[b]),
            std::span(shapes_[b]).first(ranks_[b]),
            std::span(strides_[b]).first(ranks_[b])};
  }
  std::size_t rank_ = 0, majority_ = 0;
  Buffer<std::size_t> columns_;
  std::array<std::size_t, kChannels> occupied_{}, virtuals_{};
  std::array<std::size_t, kBlocks> block_offsets_{}, counts_{}, ranks_{};
  std::array<std::array<std::size_t, 4>, kBlocks> shapes_{};
  std::array<std::array<std::ptrdiff_t, 4>, kBlocks> strides_{};
};

template <class Reference, CCSinglesPolicy singles = CCSinglesPolicy::kKeep,
          class Workspace = CCSDOrbitalWorkspace<Reference, singles>>
class OOCCSDMethod {
 public:
  using T = Reference::Scalar;
  using W = Reference::WaveFunctionType;
  using Work = Workspace;
  static_assert(Work::kSinglesPolicy == singles);
  static constexpr bool kUnrestricted = std::same_as<W, UhfWaveFunction>;
  static constexpr bool kRestrictedOpenShell =
      std::same_as<W, RohfWaveFunction>;
  static constexpr bool kDistributed =
      (kUnrestricted || kRestrictedOpenShell ||
       std::same_as<W, GhfWaveFunction> || std::same_as<W, RhfWaveFunction>) &&
      singles == CCSinglesPolicy::kKeep &&
      std::same_as<Work, CCSDOrbitalWorkspace<Reference, singles>>;
  static constexpr auto kExcitationRank = Work::Spec::kExcitationRank;
  static constexpr bool kDistributedHierarchy =
      singles == CCSinglesPolicy::kKeep && kExcitationRank > 2 &&
      requires { typename Work::Profile::DistributedKernels; };
  static constexpr bool kDistributedPSAHierarchy =
      kDistributedHierarchy &&
      (std::same_as<W, RhfWaveFunction> || kRestrictedOpenShell);
  static constexpr bool kDistributedTriples =
      (std::same_as<W, GhfWaveFunction> || kUnrestricted) &&
      singles == CCSinglesPolicy::kKeep &&
      std::same_as<typename Work::Spec, CCSpec<3>>;
  static constexpr bool kDistributedPSATriples =
      (std::same_as<W, RhfWaveFunction> || kRestrictedOpenShell) &&
      singles == CCSinglesPolicy::kKeep &&
      std::same_as<typename Work::Spec, CCSpec<3>>;
  using MethodType = Method<
      typename Reference::HamiltonianType,
      CorrelatedWaveFunction<W, OrbitalOptimizedSpec<typename Work::Spec>>>;
  template <class Input>
    requires std::same_as<
                 decltype(std::declval<const Input&>().ReferenceState()),
                 const Reference&>
  explicit OOCCSDMethod(const Input& method)
      : reference_(method.ReferenceState()),
        frozen_core_(method.FrozenCore()),
        backend_(method.Backend()),
        execution_(method.Execution()) {
    options_.primal = method.Options();
    options_.primal.energy_tolerance =
        std::min(options_.primal.energy_tolerance, 1e-13);
    options_.primal.residual_tolerance =
        std::min(options_.primal.residual_tolerance, 1e-12);
  }
  OOCCSDMethod WithOptions(OOCCSDOptions options) const {
    options.Validate();
    auto configured = *this;
    configured.options_ = options;
    return configured;
  }
  OOCCSDMethod WithGradientTolerance(double tolerance) const {
    auto options = options_;
    options.gradient_tolerance = tolerance;
    return WithOptions(options);
  }
  OOCCSDMethod WithMaxIterations(std::size_t count) const {
    auto options = options_;
    options.max_iterations = count;
    return WithOptions(options);
  }
  template <class Consume>
  void WithHessian(const OOCCSDResult<Reference, singles, Work>& result,
                   Consume&& consume, double root_tolerance = 1e-10) const {
    ArrayRequire(result.Report().frozen_core == frozen_core_,
                 ArrayErrorCode::kLayout);
    WithCorrelatedHessian<Work>(reference_, result, backend_, execution_,
                                options_.adjoint, root_tolerance,
                                std::as_bytes(std::span(this, 1)),
                                std::forward<Consume>(consume));
  }
  SolverReport HessianInto(const OOCCSDResult<Reference, singles, Work>& result,
                           std::span<const T> direction, std::span<T> output,
                           double root_tolerance = 1e-10) const {
    CheckCorrelatedHessianOutput(result, direction, output);
    SolverReport report;
    WithHessian(
        result, [&](auto& apply) { report = apply(direction, output); },
        root_tolerance);
    return report;
  }
#if defined(AUTOQC_USE_HDF5)
  OOCCSDMethod WithAmplitudeStorage(CCAmplitudeStorage storage) const
    requires((kDistributed && kUnrestricted) || kDistributedHierarchy)
  {
    auto configured = *this;
    configured.amplitude_storage_ = storage;
    return configured;
  }
#endif
  // Include cc/distributed_orbital.hpp for the collective OO-CCSD driver.
  DistributedOOCCSDResult<Reference> Run(
      ExecutionContext& context, std::span<const T> initial_point = {}) const
    requires kDistributed;
  DistributedOOCCSDResult<Reference, kExcitationRank> Run(
      ExecutionContext& context, std::span<const T> initial_point = {}) const
    requires kDistributedHierarchy;
  DistributedOOCCSDResult<Reference, kExcitationRank> RunStationary(
      ExecutionContext& context, std::span<const T> initial_point = {}) const
    requires kDistributedHierarchy;
#if defined(AUTOQC_USE_HDF5)
  DistributedOOCCSDResult<Reference> Run(
      ScratchSession& scratch, std::span<const T> initial_point = {}) const
    requires kDistributed;
  DistributedOOCCSDResult<Reference, kExcitationRank> Run(
      ScratchSession& scratch, std::span<const T> initial_point = {}) const
    requires kDistributedHierarchy;
  DistributedOOCCSDResult<Reference, kExcitationRank> RunStationary(
      ScratchSession& scratch, std::span<const T> initial_point = {}) const
    requires kDistributedHierarchy;
  static constexpr std::size_t kCheckpointRank =
      kDistributedHierarchy ? kExcitationRank : 2;
  using DistributedCheckpointResult =
      DistributedOOCCSDResult<Reference, kCheckpointRank>;
  static constexpr std::string_view kCheckpointName = [] {
    if constexpr (kCheckpointRank > 3) {
      if constexpr (kRestrictedOpenShell) {
        return "oo-rocc-hierarchy.chk";
      } else if constexpr (std::same_as<W, RhfWaveFunction>) {
        return "oo-rcc-hierarchy.chk";
      } else if constexpr (kUnrestricted) {
        return "oo-ucc-hierarchy.chk";
      } else {
        return "oo-gcc-hierarchy.chk";
      }
    } else if constexpr (kCheckpointRank == 3) {
      return kDistributedPSATriples
                 ? (kRestrictedOpenShell ? "oo-roccsdt.chk" : "oo-rccsdt.chk")
                 : (kUnrestricted ? "oo-uccsdt.chk" : "oo-gccsdt.chk");
    } else {
      return kUnrestricted                      ? "oo-uccsd.chk"
             : std::same_as<W, RhfWaveFunction> ? "oo-rccsd.chk"
             : kRestrictedOpenShell             ? "oo-roccsd.chk"
                                                : "oo-gccsd.chk";
    }
  }();
  std::pair<OOCCSDReport, ScratchPath> RunToCheckpoint(
      ScratchSession& session, ScratchSession& scratch,
      std::span<const T> initial_point = {},
      std::string_view name = kCheckpointName, std::uint64_t generation = 1,
      std::string_view restart_path = {},
      std::uint64_t restart_generation = 0) const
    requires kDistributedHierarchy;
  ScratchPath SaveCheckpoint(ScratchSession& session,
                             const DistributedCheckpointResult& result,
                             std::string_view name = kCheckpointName,
                             std::uint64_t generation = 1) const
    requires(kDistributed || kDistributedHierarchy);
  DistributedCheckpointResult LoadCheckpoint(ExecutionContext& context,
                                             std::string_view path,
                                             std::uint64_t generation = 0) const
    requires(kDistributed || kDistributedHierarchy);
  DistributedCheckpointResult RunFromCheckpoint(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation = 0, ScratchSession* scratch = nullptr) const
    requires(kDistributed || kDistributedHierarchy);
#endif
  OOCCSDResult<Reference, singles, Work> Run(
      std::span<const T> initial_point = {}) const {
    return RunLocal<false>(initial_point);
  }
  // Find a zero of the relaxed orbital gradient, allowing saddle points.
  OOCCSDResult<Reference, singles, Work> RunStationary(
      std::span<const T> initial_point = {}) const {
    return RunLocal<true>(initial_point);
  }

 private:
  template <bool stationary>
  OOCCSDResult<Reference, singles, Work> RunLocal(
      std::span<const T> initial_point,
      std::pair<CCSDReport, SolverReport>* inner_reports = nullptr) const {
    if constexpr ((kUnrestricted && kDistributed) || kDistributedHierarchy) {
      ArrayRequire(amplitude_storage_ == UCCSDAmplitudeStorage::kAuto,
                   ArrayErrorCode::kLayout);
    }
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
    OOCCSDResult<Reference, singles, Work> result(reference_);
    auto& report = result.report_;
    report.singles_policy = singles;
    report.frozen_core = frozen_core_;
    report.fixed_metadata_bytes = ArraySizeAdd(
        sizeof(Physical),
        ArraySizeAdd(
            sizeof(Work),
            ArraySizeAdd(
                sizeof(result),
                ArraySizeAdd(
                    sizeof(std::array<std::optional<SCFOrbitalChart>, sets>),
                    sizeof(SolverWorkspacePlan<NDArraySpace<T>>) +
                        sizeof(
                            SolverWorkspacePlan<NDArraySpace<T, double>>)))));
    if constexpr (stationary) {
      report.fixed_metadata_bytes = ArraySizeAdd(
          report.fixed_metadata_bytes, 3 * sizeof(std::array<Buffer<T>, sets>));
    }
    const auto fixed_admission =
        owner->ReserveExternalBytes(report.fixed_metadata_bytes);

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
                const auto selected_spin = std::same_as<W, RohfWaveFunction>
                                               ? spin ^ method.MajoritySpin()
                                               : spin;
                const auto o = method.Occupied()[selected_spin];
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
          result.rank_ = rank;
          result.majority_ = method.MajoritySpin();
          result.columns_ = AllocateSolverBuffer<std::size_t>(
              allocator, ArrayMultiply(2 * channels, rank));
          for (std::size_t s = 0; s < channels; ++s) {
            const auto o = method.Occupied()[s], v = method.Virtuals()[s];
            result.occupied_[s] = o.size();
            result.virtuals_[s] = v.size();
            std::ranges::copy(o, result.columns_.Span().begin() + 2 * s * rank);
            std::ranges::copy(
                v, result.columns_.Span().begin() + (2 * s + 1) * rank);
          }
          std::size_t coordinate_offset = 0;
          for (std::size_t b = 0; b < Work::kBlocks; ++b) {
            const auto view = method.Amplitude(result.amplitudes_.Span(), b);
            result.block_offsets_[b] = coordinate_offset;
            coordinate_offset = ArraySizeAdd(coordinate_offset, view.Size());
            result.counts_[b] = view.Size();
            result.ranks_[b] = view.Rank();
            std::ranges::copy(view.shape(), result.shapes_[b].begin());
            std::ranges::copy(view.strides(), result.strides_[b].begin());
          }
          ArrayRequire(coordinate_offset == count, ArrayErrorCode::kShape);
          auto point = result.point_.Span(), gradient = result.gradient_.Span();
          std::fill(point.begin(), point.end(), T{});
          if (!initial_point.empty()) {
            std::ranges::copy(initial_point, point.begin());
          }
          std::fill(result.amplitudes_.Span().begin(),
                    result.amplitudes_.Span().end(), T{});
          std::fill(result.lambda_.Span().begin(), result.lambda_.Span().end(),
                    T{});
          auto q_work = allocate(count), z_work = allocate(count);
          auto q = q_work.Span(), z = z_work.Span();
          auto r = allocate(count), candidate = allocate(count),
               fields = allocate(method.FieldElements()),
               adjoint_scratch = allocate(method.AdjointWorkspaceElements());
          auto gaps = AllocateSolverBuffer<double>(phase.GetAllocator(), count);
          auto physical_scratch = allocate(physical.VjpWorkspaceElements()),
               chart_scratch = allocate(chart_scratch_count);
          auto trial = allocate(coordinates), direction = allocate(coordinates),
               old_gradient = allocate(coordinates),
               step = allocate(coordinates), difference = allocate(coordinates);
          const NDArraySpace<T> inner(count);
          const NDArraySpace<T, double> outer(coordinates), mixing_space(count);
          auto inner_options = options_.adjoint;
          inner_options.restart =
              std::max(1UZ, std::min(count, inner_options.restart));
          inner_options.execution = {threading.blas_threads, execution_.blas};
          auto primal_options = options_.primal;
          primal_options.mixing.execution = inner_options.execution;
          const auto mixing_plan =
              DIISWorkspace(mixing_space, mixing_space, primal_options.mixing,
                            owner->AvailableBytes());
          auto mixing_data = mixing_plan.Allocate(phase.GetAllocator());
          if (!mixing_data) {
            throw std::bad_alloc();
          }
          MixingWorkspace mixing(mixing_plan, mixing_space, mixing_space,
                                 mixing_data.Value().Span());
          const auto krylov_plan =
              GmresWorkspace(inner, inner_options, owner->AvailableBytes());
          auto krylov_data = krylov_plan.Allocate(phase.GetAllocator());
          if (!krylov_data) {
            throw std::bad_alloc();
          }
          SolverWorkspace krylov(krylov_plan, inner,
                                 krylov_data.Value().Span());
          auto outer_options = inner_options;
          outer_options.restart = std::max(
              1UZ, std::min(outer.Dimension(), options_.adjoint.restart));
          outer_options.tolerance = {0., .01};
          const auto outer_plan = [&] {
            if constexpr (stationary) {
              return GmresWorkspace(outer, outer_options,
                                    owner->AvailableBytes(), true);
            } else {
              return BFGSWorkspace(outer, options_.history,
                                   owner->AvailableBytes());
            }
          }();
          auto outer_data = outer_plan.Allocate(phase.GetAllocator());
          if (!outer_data) {
            throw std::bad_alloc();
          }
          SolverWorkspace search(outer_plan, outer, outer_data.Value().Span());
          const auto vector = [](auto data) {
            return NDArray<typename decltype(data)::element_type, 1>(
                data, {data.size()});
          };
          const auto zero = [](auto values) {
            std::fill(values.begin(), values.end(), T{});
          };
          struct Evaluation {
            SolverStatus status = SolverStatus::kPartial;
            CCSDReport primal;
            SolverReport adjoint;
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
            std::ranges::copy(result.amplitudes_.Span(), q.begin());
            std::ranges::copy(result.lambda_.Span(), z.begin());
            try {
              method.GapsInto(gaps.Span());
              const auto reference_energy =
                  physical.ReferenceEnergy(physical.Values());
              CCSDIterateInto<T>(
                  q, r.Span(), candidate.Span(), gaps.Span(), primal_options,
                  primal_options.mixing, mixing, value.primal, [&] {
                    return method.ValueResidualInto(q, r.Span()) -
                           reference_energy;
                  });
              // Reuse the later adjoint workspace; failed DIIS is not a root.
              auto correction = adjoint_scratch.Span().first(count);
              auto rhs = adjoint_scratch.Span().subspan(count, count);
              for (std::size_t iteration = 0;
                   value.primal.status == SolverStatus::kIterationLimit &&
                   iteration < options_.newton_iterations;
                   ++iteration) {
                for (std::size_t p = 0; p < count; ++p) {
                  correction[p] = T{};
                  rhs[p] = -r.Span()[p];
                }
                const auto action = [&](auto x, auto y) {
                  ArrayRequire(x.strides()[0] == 1 && y.strides()[0] == 1,
                               ArrayErrorCode::kLayout);
                  method.JvpInto(q, std::span<const T>(x.data(), x.Size()), {},
                                 std::span<T>(y.data(), y.Size()));
                };
                const auto identity = [&](auto x, auto y, SolverStep) {
                  inner.Copy(x, y);
                };
                auto solve_options = inner_options;
                solve_options.tolerance.absolute =
                    std::min(solve_options.tolerance.absolute,
                             .1 * primal_options.residual_tolerance);
                const auto solved = GmresInto(
                    inner, action, identity, vector(std::span<const T>(rhs)),
                    vector(correction), solve_options, krylov);
                report.primal_newton_matvecs += solved.work.a_calls;
                if (solved.status != SolverStatus::kConverged ||
                    !solved.output_valid) {
                  value.primal.status =
                      solved.status == SolverStatus::kConverged
                          ? SolverStatus::kBreakdown
                          : solved.status;
                  break;
                }
                const auto norm = inner.Norm(vector(correction));
                const auto radius = options_.max_root_step *
                                    std::max(1., inner.Norm(vector(q)));
                if (!std::isfinite(norm)) {
                  value.primal.status = SolverStatus::kNonfinite;
                  break;
                }
                const auto scale = norm > radius ? radius / norm : 1.;
                for (std::size_t p = 0; p < count; ++p) {
                  candidate.Span()[p] = q[p] + T(scale) * correction[p];
                }
                const auto energy =
                    method.ValueResidualInto(candidate.Span(), r.Span()) -
                    reference_energy;
                const auto residual = inner.Norm(vector(r.Span()));
                if (!SolverFinite(energy) || !std::isfinite(residual)) {
                  value.primal.status = SolverStatus::kNonfinite;
                  break;
                }
                std::ranges::copy(candidate.Span(), q.begin());
                value.primal.energy_change = std::hypot(
                    std::real(energy) - value.primal.correlation_energy,
                    std::imag(energy) - value.primal.imaginary_energy);
                value.primal.correlation_energy = std::real(energy);
                value.primal.imaginary_energy = std::imag(energy);
                value.primal.residual_norm = residual;
                ++value.primal.iterations;
                ++report.primal_newton_steps;
                value.primal.converged =
                    residual <= primal_options.residual_tolerance &&
                    value.primal.energy_change <=
                        primal_options.energy_tolerance;
                if (value.primal.converged) {
                  value.primal.status = SolverStatus::kConverged;
                }
              }
              report.primal_iterations += value.primal.iterations;
              value.energy = method.ValueResidualInto(q, r.Span());
              value.primal.residual_norm = inner.Norm(vector(r.Span()));
              value.status = value.primal.status;
              if (value.status != SolverStatus::kConverged ||
                  !SolverFinite(value.energy) ||
                  !std::isfinite(value.primal.residual_norm) ||
                  value.primal.residual_norm >
                      primal_options.residual_tolerance) {
                if (!SolverFinite(value.energy) ||
                    !std::isfinite(value.primal.residual_norm)) {
                  value.status = SolverStatus::kNonfinite;
                } else if (value.status == SolverStatus::kConverged) {
                  value.status = SolverStatus::kIterationLimit;
                }
                ++report.inner_failures;
                return value;
              }
              if (report.output_valid) {
                double distance = 0;
                for (std::size_t k = 0; k < count; ++k) {
                  distance = std::hypot(
                      distance, std::abs(q[k] - result.amplitudes_.Span()[k]));
                }
                if (distance >
                    options_.max_root_step *
                        std::max(1., inner.Norm(
                                         vector(result.amplitudes_.Span())))) {
                  value.status = SolverStatus::kInvalidAssumption;
                  ++report.root_rejections;
                  return value;
                }
              }
              value.adjoint = method.AdjointInto(
                  q, z, fields.Span(), inner_options, krylov,
                  adjoint_scratch.Span(), primal_options.residual_tolerance);
              report.adjoint_matvecs += value.adjoint.work.a_calls;
              value.status = value.adjoint.status;
              if (value.status != SolverStatus::kConverged ||
                  !value.adjoint.output_valid) {
                ++report.inner_failures;
                return value;
              }
            } catch (const ArrayError& error) {
              if (error.Code() != ArrayErrorCode::kNumeric) {
                throw;
              }
              value.status = SolverStatus::kBreakdown;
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
          result_bytes = ArraySizeAdd(result_bytes, result.columns_.Bytes());
          report.result_bytes = result_bytes;
          const auto n = scf.Molecule().NumAOs(scf.Frame().representation);
          if constexpr (requires { method.PrepareExecution(); }) {
            method.PrepareExecution();
          }
          report.resident_allocation_bytes = ArraySizeAdd(
              result_bytes,
              ArraySizeAdd(
                  ArrayMultiply(ArrayProduct(std::array{n, n, n, n}),
                                sizeof(double)),
                  ArraySizeAdd(phase.Stats().live_bytes,
                               ArraySizeAdd(physical.Bytes() - sizeof(physical),
                                            method.Bytes() - sizeof(method)))));
          const auto allocation_count = [&] {
            return phase.Stats().allocations + method.Allocations() +
                   physical.Allocations();
          };
          const auto accept = [&] {
            std::ranges::copy(q, result.amplitudes_.Span().begin());
            std::ranges::copy(z, result.lambda_.Span().begin());
          };
          const auto optimize = [&](auto&& newton) {
            const auto allocations = allocation_count();
            auto accepted = OptimizeCorrelatedOrbitalsInto(
                outer, search, vector(point), vector(gradient),
                vector(trial.Span()), vector(direction.Span()),
                vector(old_gradient.Span()), vector(step.Span()),
                vector(difference.Span()), options_, report, evaluate, accept,
                nullptr, newton);
            report.hot_controlled_allocations =
                allocation_count() - allocations;
            return accepted;
          };
          Evaluation accepted;
          if constexpr (stationary) {
            const auto initial_bytes = phase.Stats().live_bytes;
            WithCorrelatedHessianAction(
                result, physical, method, charts, result.offsets_, phase,
                inner_options, krylov, 1e-10, std::as_bytes(std::span(this, 1)),
                [&](auto& hessian) {
                  report.resident_allocation_bytes =
                      ArraySizeAdd(report.resident_allocation_bytes,
                                   phase.Stats().peak_bytes - initial_bytes);
                  accepted =
                      optimize([&](const Evaluation& current, auto& workspace,
                                   auto g, auto rhs, auto delta) {
                        report.primal_status = current.primal.status;
                        report.adjoint_status = current.adjoint.status;
                        const auto apply = [&](auto x, auto y) {
                          const auto action =
                              hessian(std::span(x.data(), x.Size()),
                                      std::span(y.data(), y.Size()));
                          return action.output_valid && action.final_verified;
                        };
                        return CorrelatedStationaryDirectionInto(
                            outer, current.norm, g, rhs, delta, outer_options,
                            workspace, apply, report.orbital_hessian_matvecs);
                      });
                });
          } else {
            accepted = optimize(nullptr);
          }
          report.total_energy = std::real(accepted.energy);
          report.imaginary_energy = std::imag(accepted.energy);
          report.reference_energy = accepted.reference;
          report.gradient_norm = accepted.norm;
          report.primal_status = accepted.primal.status;
          report.adjoint_status = accepted.adjoint.status;
          report.primal_residual = accepted.primal.residual_norm;
          report.adjoint_residual = accepted.adjoint.true_residual;
          if (inner_reports) {
            *inner_reports = {accepted.primal, accepted.adjoint};
          }
        });
    report.external_payload_bytes = external.first;
    // BLAS/LAPACK workspace remains external even if the GTO provider is
    // bounded.
    report.unbounded_external = true;
    return result;
  }

#if defined(AUTOQC_USE_HDF5)
  DistributedCheckpointResult LoadCheckpointImpl(
      ExecutionContext& context, std::string_view path,
      std::uint64_t generation, const CCArchivedRootTarget* target) const
    requires(kDistributed || kDistributedHierarchy);
  template <std::size_t rank, class State>
  static auto CheckpointAmplitude(State& state, bool left, std::size_t block);
#endif

  struct CheckpointOutput;
  template <std::size_t excitation_rank = 2, bool stationary = false>
  DistributedOOCCSDResult<Reference, excitation_rank> RunCollective(
      ExecutionContext& context, ScratchSession* scratch,
      std::span<const T> initial_point,
      DistributedOOCCSDResult<Reference, excitation_rank>* restart = nullptr,
      CheckpointOutput* checkpoint = nullptr) const
    requires((excitation_rank == 2 && kDistributed) ||
             (excitation_rank == kExcitationRank && kDistributedHierarchy));

  Reference reference_;
  std::size_t frozen_core_;
  GtoBackend backend_;
  ExecutionPolicy execution_;
  OOCCSDOptions options_;
  UCCSDAmplitudeStorage amplitude_storage_ = UCCSDAmplitudeStorage::kAuto;
};

template <CCSinglesPolicy singles = CCSinglesPolicy::kKeep, class Reference>
auto OO(const CCSDMethod<Reference>& method) {
  return OOCCSDMethod<Reference, singles>(method);
}
template <CCSinglesPolicy singles = CCSinglesPolicy::kKeep, class Reference>
auto OO(const UnrestrictedCCSDMethod<Reference>& method) {
  return OOCCSDMethod<Reference, singles>(method);
}
template <CCSinglesPolicy singles = CCSinglesPolicy::kKeep, class Reference>
auto OO(const RestrictedOpenShellCCSDMethod<Reference>& method) {
  return OOCCSDMethod<Reference, singles>(method);
}

// The source method supplies only reference/configuration; no CCSD is executed.
template <class Reference>
auto OCCD(const Reference& reference) {
  return OO<CCSinglesPolicy::kOmit>(CCSD(reference));
}

}  // namespace autoqc
#endif  // AUTOQC_CC_ORBITAL_HPP
