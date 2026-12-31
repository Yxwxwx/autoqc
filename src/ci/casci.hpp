#ifndef AUTOQC_CI_CASCI_HPP
#define AUTOQC_CI_CASCI_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

#include "ao2mo/fitting.hpp"
#include "ao2mo/gto.hpp"
#include "ao2mo/kernels.hpp"
#include "ao2mo/plan.hpp"
#include "ci/fcisolver.hpp"
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "ci/relativistic.hpp"
#include "ci/space.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "orbitals/uno.hpp"
#include "scf/iteration.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/threading.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <LapackScalar T>
class PreparedOrbitals;

struct CASCIOrbitals {
  std::span<const std::size_t> active;
  // Preserve partial aggregate initialization under
  // -Wmissing-field-initializers.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::span<const std::size_t> inactive{};
};

// The HF binding supplies the physical Hamiltonian and the converged result
// supplies the orbital frame. Integral-consuming callbacks are synchronous.
template <class HF, bool use_uno = false>
class CASCI {
  using Representation = typename decltype([] {
    if constexpr (requires { typename HF::Model::Representation; }) {
      return std::type_identity<typename HF::Model::Representation>{};
    } else {
      return std::type_identity<SpatialAo>{};
    }
  }())::type;
  using WaveFunction = typename HF::WaveFunctionType;
  static constexpr bool kSpatial = std::same_as<Representation, SpatialAo>;
  static constexpr bool kROHF =
      kSpatial && std::same_as<WaveFunction, RohfWaveFunction>;
  static constexpr bool kUHF =
      kSpatial && std::same_as<WaveFunction, UhfWaveFunction>;
  static_assert(!use_uno || kUHF);
  static constexpr bool kSharedOpenShell = kROHF || use_uno;
  static constexpr bool kRestricted =
      kSharedOpenShell ||
      (kSpatial && std::same_as<WaveFunction, RhfWaveFunction>);
  static constexpr bool kUnrestricted = kUHF && !use_uno;
  static constexpr bool kGeneral =
      kSpatial && std::same_as<WaveFunction, GhfWaveFunction>;
  static constexpr std::size_t kChannels = kUnrestricted ? 2 : 1;
  static constexpr std::size_t kReferenceChannels =
      kUnrestricted || kSharedOpenShell ? 2 : 1;
  static_assert(!kSpatial || kRestricted || kUnrestricted || kGeneral);

 public:
  using Scalar = typename HF::Scalar;

  CASCI(const HF& hf, const SCFResult<Scalar>& reference,
        CASCIOrbitals orbitals)
  requires(!use_uno) : hf_(hf), reference_(reference) {
    for (auto spin = 0UZ; spin < kChannels; ++spin) {
      SetOrbitals(spin, orbitals);
    }
    ValidateElectrons();
  }
  CASCI(const HF& hf, const SCFResult<Scalar>& reference,
        const NaturalOrbitals<Scalar>& uno, CASCIOrbitals orbitals)
  requires use_uno : hf_(hf), reference_(reference), uno_(&uno) {
    ArrayRequire(reference.Channels() == kReferenceChannels &&
                     uno.SourceConverged() &&
                     uno.Frame() == reference.Frame() &&
                     uno.SourceIdentity() == reference.Identity() &&
                     uno.Report().density_identity ==
                         UNODensityIdentity<Scalar>(
                             reference.Frame(),
                             {reference.Overlap(), reference.Density(0),
                              reference.Density(1)}),
                 ArrayErrorCode::kLayout);
    SetOrbitals(0, orbitals);
    ValidateElectrons();
  }
  CASCI(const HF& hf, const SCFResult<Scalar>& reference,
        const std::array<CASCIOrbitals, 2>& orbitals)
  requires kUnrestricted : hf_(hf), reference_(reference) {
    SetOrbitals(0, orbitals[0]);
    SetOrbitals(1, orbitals[1]);
    ValidateElectrons();
  }
  CASCI(const HF& hf, const PreparedOrbitals<Scalar>& prepared)
  requires(!use_uno && !kUnrestricted)
      : hf_(hf),
        reference_(prepared.Reference()),
        prepared_trial_(&prepared.Trial()),
        prepared_bytes_(prepared.Bytes()) {
    ArrayRequire(reference_.Identity() == hf_.Identity() &&
                     reference_.Frame() == hf_.Frame() &&
                     reference_.Molecule().View().state_hash ==
                         hf_.Molecule().View().state_hash,
                 ArrayErrorCode::kLayout);
    SetOrbitals(0, {prepared.ActiveOrbitals(), prepared.InactiveOrbitals()},
                prepared.Selection().active_electrons);
    ValidateElectrons();
  }
  CASCI(HF&&, const PreparedOrbitals<Scalar>&) = delete;
  CASCI(const HF&, const PreparedOrbitals<Scalar>&&) = delete;
  CASCI(HF&&, const SCFResult<Scalar>&, CASCIOrbitals) = delete;
  CASCI(HF&&, const SCFResult<Scalar>&,
        const std::array<CASCIOrbitals, 2>&) = delete;
  CASCI(HF&&, const SCFResult<Scalar>&, const NaturalOrbitals<Scalar>&,
        CASCIOrbitals) = delete;
  CASCI(const HF&, const SCFResult<Scalar>&, const NaturalOrbitals<Scalar>&&,
        CASCIOrbitals) = delete;

  std::span<const std::size_t> ActiveOrbitals(std::size_t spin = 0) const& {
    ArrayRequire(spin < kChannels, ArrayErrorCode::kBounds);
    return columns_[spin].Span().first(column_count_[spin]);
  }
  std::span<const std::size_t> InactiveOrbitals(std::size_t spin = 0) const& {
    ArrayRequire(spin < kChannels, ArrayErrorCode::kBounds);
    return columns_[spin].Span().subspan(column_count_[spin]);
  }
  std::size_t ActiveElectrons() const {
    if constexpr (kUnrestricted) {
      return active_electrons_[0] + active_electrons_[1];
    }
    return active_electrons_[0];
  }
  std::size_t ActiveElectrons(std::size_t spin) const
    requires kUnrestricted
  {
    ArrayRequire(spin < kChannels, ArrayErrorCode::kBounds);
    return active_electrons_[spin];
  }
  // Full dimension of the selected space with the reference electron counts.
  std::size_t ActiveSpaceDimension() const {
    if constexpr (kUnrestricted) {
      return ArrayMultiply(
          CIDeterminantSpace::Dimension(column_count_[0], active_electrons_[0]),
          CIDeterminantSpace::Dimension(column_count_[1],
                                        active_electrons_[1]));
    }
    return CIDeterminantSpace::Dimension(
        ArrayMultiply(column_count_[0], kRestricted ? 2UZ : 1UZ),
        ActiveElectrons());
  }

  template <class Symmetry = NoSymmetry, class Use>
  void WithFCISolver(ExecutionContext& context, Use&& use) const {
    using S = CISolverSymmetry<
        std::conditional_t<kUnrestricted && std::same_as<Symmetry, NoSymmetry>,
                           FixedSz, Symmetry>>;
    WithHamiltonian<S>(context, [&](auto hamiltonian) {
      CILocalBackend backend{hf_.Molecule(), context.MemoryLimit()};
      auto solver = [&] {
        if constexpr (kSpatial &&
                      std::same_as<typename S::SpinType, NoSpinRestriction>) {
          // Preserve the full, interleaved total-N basis of this entry.
          return Method<decltype(hamiltonian), SpinOrbitalFCI, S>::Bind(
              hamiltonian, backend);
        } else {
          return CISolver(hamiltonian, backend, S{});
        }
      }();
      std::forward<Use>(use)(solver);
    });
  }

  // The callback borrows the prepared Hamiltonian and must finish before
  // returning. A trial changes the frame without changing the HF reference.
  template <class Symmetry = NoSymmetry, class Use>
  void WithHamiltonian(ExecutionContext& context, Use&& use,
                       const CITrialOrbitals<Scalar>* trial = nullptr) const {
    context.MatchWords(std::array<std::uint64_t, 1>{trial != nullptr});
    context.Validate([&] {
      if (trial) {
        ArrayRequire((kRestricted && !use_uno) || !kSpatial || prepared_trial_,
                     ArrayErrorCode::kLayout);
        (void)trial->Coefficients(reference_);
      }
    });
    if constexpr (kSpatial) {
      WithSpatialHamiltonian<Scalar, Symmetry>(context, std::forward<Use>(use),
                                               trial);
    } else {
      WithSpinorHamiltonian<Symmetry>(context, std::forward<Use>(use), trial);
    }
  }

  template <class Solver>
  void SolveInto(ExecutionContext& context, Solver& solver,
                 std::span<double> energies) const {
    const auto solve = [&](auto hamiltonian) {
      solver.SolveInto(hamiltonian, energies);
    };
    if constexpr (
        kGeneral &&
        !requires(CIHamiltonianView<Scalar> complex) {
          solver.SolveInto(complex, energies);
        } &&
        requires(CIHamiltonianView<double> real) {
          solver.SolveInto(real, energies);
        }) {
      WithSpatialHamiltonian<double>(context, solve);
    } else if constexpr (kSpatial) {
      WithSpatialHamiltonian<Scalar>(context, solve);
    } else {
      // Keep the original HF frame and give the active solver the full ERIs.
      WithSpinorHamiltonian<NoSymmetry>(context, solve);
    }
  }

 private:
  NDArray<const Scalar, 2> Coefficients(
      std::size_t spin, const CITrialOrbitals<Scalar>* trial) const {
    if constexpr (use_uno) {
      return uno_->Coefficients();
    }
    return trial ? trial->Coefficients(reference_)
                 : reference_.Coefficients(spin);
  }

  void SetOrbitals(std::size_t spin, CASCIOrbitals orbitals,
                   std::optional<std::size_t> prepared_electrons = {}) {
    ArrayRequire(reference_.Channels() == kReferenceChannels,
                 ArrayErrorCode::kLayout);
    const auto rank = use_uno ? uno_->Report().rank : reference_.Report().rank;
    ValidateCIColumns(orbitals.active, orbitals.inactive, rank);
    constexpr auto full = kRestricted ? 2UZ : 1UZ;
    const auto frozen_electrons = ArrayMultiply(full, orbitals.inactive.size());
    if constexpr (use_uno) {
      // Natural occupations guide the selection. The CAS fixes the inactive
      // occupation to two and the external occupation to zero.
      active_electrons_[spin] = reference_.Molecule().View().electrons;
    } else if (prepared_electrons) {
      active_electrons_[spin] =
          ArraySizeAdd(frozen_electrons, *prepared_electrons);
    } else {
      const auto occupations = reference_.Occupations(spin);
      const auto occupation = [&](std::size_t i) {
        if constexpr (kROHF) {
          return occupations[i] + reference_.Occupations(1)[i];
        }
        return occupations[i];
      };
      for (auto i : orbitals.inactive) {
        ArrayRequire(occupation(i) == full, ArrayErrorCode::kLayout);
      }
      for (auto i = 0UZ; i < occupations.size(); ++i) {
        const auto value = occupation(i);
        if (value != 0.) {
          ArrayRequire((value == full || (kROHF && value == 1.)) &&
                           (std::ranges::find(orbitals.active, i) !=
                                orbitals.active.end() ||
                            std::ranges::find(orbitals.inactive, i) !=
                                orbitals.inactive.end()),
                       ArrayErrorCode::kLayout);
          active_electrons_[spin] += as<std::size_t>(value);
        }
      }
    }
    ArrayRequire(frozen_electrons <= active_electrons_[spin],
                 ArrayErrorCode::kLayout);
    active_electrons_[spin] -= frozen_electrons;
    column_count_[spin] = orbitals.active.size();
    ArrayRequire(
        active_electrons_[spin] <= ArrayMultiply(full, column_count_[spin]),
        ArrayErrorCode::kLayout);
    columns_[spin] = AllocateSolverBuffer<std::size_t>(
        reference_.Molecule().GetAllocator(),
        ArraySizeAdd(column_count_[spin], orbitals.inactive.size()));
    auto columns = columns_[spin].Span();
    std::ranges::copy(orbitals.active, columns.begin());
    std::ranges::copy(orbitals.inactive,
                      columns.subspan(column_count_[spin]).begin());
  }

  void ValidateElectrons() const {
    auto electrons = ActiveElectrons();
    for (auto spin = 0UZ; spin < kChannels; ++spin) {
      electrons =
          ArraySizeAdd(electrons, ArrayMultiply(InactiveOrbitals(spin).size(),
                                                kRestricted ? 2UZ : 1UZ));
    }
    ArrayRequire(electrons == reference_.Molecule().View().electrons,
                 ArrayErrorCode::kLayout);
  }

  template <class T>
  static T IntegralValue(Scalar value) {
    if constexpr (std::same_as<T, Scalar>) {
      return value;
    } else {
      ArrayRequire(
          CIHamiltonianView<Scalar>::Equal(value, Scalar(std::real(value))),
          ArrayErrorCode::kNumeric);
      return std::real(value);
    }
  }

  template <class T>
  void SpatialOneBody(ExecutionContext& context, BudgetAllocator<>& budget,
                      const std::array<NDArray<T, 2>, kChannels>& one,
                      double& core, double scale,
                      const CITrialOrbitals<Scalar>* trial) const {
    const auto n = reference_.Frame().dimension;
    const std::array shape{kReferenceChannels, n, n};
    const auto frozen = !InactiveOrbitals().empty() ||
                        (kUnrestricted && !InactiveOrbitals(1).empty());
    const auto root = context.Rank() == 0;
    const auto allocator = budget.GetAllocator();
    Buffer<Scalar> memory_d, memory_v;
    NDArray<Scalar, 3> density, potential;
    const auto channel = [&](auto view, std::size_t spin) {
      return NDArray<Scalar, 2>(view.Storage().subspan(spin * n * n, n * n),
                                {n, n});
    };
    if (frozen) {
      context.Validate([&] {
        if (root) {
          const auto size = ArrayProduct(shape);
          memory_d = AllocateSolverBuffer<Scalar>(allocator, size);
          memory_v = AllocateSolverBuffer<Scalar>(allocator, size);
          density = {memory_d.Span(), shape};
          potential = {memory_v.Span(), shape};
          for (auto spin = 0UZ; spin < kChannels; ++spin) {
            const auto cols = InactiveOrbitals(spin);
            auto pack = AllocateSolverBuffer<Scalar>(
                allocator, ArrayMultiply(n, cols.size()));
            const NDArray<Scalar, 2> c(pack.Span(), {n, cols.size()});
            AO2MOSelection<Scalar>{reference_.Frame(),
                                   {reference_.Identity(), 1},
                                   Coefficients(spin, trial),
                                   cols,
                                   spin}
                .PackInto(c);
            MatmulInto(c.AsConst(), c.Adjoint(), channel(density, spin), {},
                       Scalar(kRestricted && !kSharedOpenShell ? 2. : 1.));
          }
          if constexpr (kSharedOpenShell) {
            CopyInto(channel(density, 0).AsConst(), channel(density, 1));
          }
        }
      });
      if (scale != 0.) {
        const auto available = context.MinCount(budget.AvailableBytes());
        const auto limit = ArraySizeAdd(available, reference_.Bytes());
        hf_.WithResponse(
            context, reference_,
            [&](const auto& response, std::size_t) {
              response(reference_.Frame(), density.AsConst(), potential);
            },
            limit);
      } else if (root) {
        FillInto(potential, Scalar{});
      }
    }
    context.Validate([&] {
      if (!root) {
        return;
      }
      const auto h = reference_.Hcore();
      for (auto spin = 0UZ; spin < kChannels; ++spin) {
        const auto cols = ActiveOrbitals(spin);
        const auto width = cols.size();
        const auto nm = ArrayMultiply(n, width);
        auto pack = AllocateSolverBuffer<Scalar>(allocator, nm);
        auto w = AllocateSolverBuffer<Scalar>(allocator, nm);
        auto projected =
            AllocateSolverBuffer<Scalar>(allocator, one[spin].Size());
        const NDArray<Scalar, 2> c(pack.Span(), {n, width});
        const NDArray<Scalar, 2> tmp(w.Span(), {n, width});
        const NDArray<Scalar, 2> active(projected.Span(), {width, width});
        AO2MOSelection<Scalar>{reference_.Frame(),
                               {reference_.Identity(), 1},
                               Coefficients(spin, trial),
                               cols,
                               spin}
            .PackInto(c);
        MatmulInto(h, c.AsConst(), tmp);
        if (frozen) {
          const auto v = channel(potential, spin).AsConst();
          const auto d = channel(density, spin).AsConst();
          MatmulInto(v, c.AsConst(), tmp, {}, Scalar{1}, Scalar{1});
          for (auto p = 0UZ; p < n; ++p) {
            for (auto q = 0UZ; q < n; ++q) {
              core += (kSharedOpenShell ? 2. : 1.) *
                      std::real(d.At({q, p}) *
                                (h.At({p, q}) + Scalar{.5} * v.At({p, q})));
            }
          }
        }
        MatmulInto(c.Adjoint(), tmp.AsConst(), active);
        CIProjectNativeMatrix(active);
        std::ranges::transform(projected.Span(), one[spin].Storage().begin(),
                               IntegralValue<T>);
      }
    });
  }

  template <class T, std::size_t count>
  void SpatialTwoBody(const std::array<NDArray<T, 4>, count>& eri,
                      BudgetAllocator<>& budget, const ExecutionPolicy& policy,
                      double scale,
                      const CITrialOrbitals<Scalar>* trial) const {
    if (scale == 0.) {
      for (const auto out : eri) {
        FillInto(out, T{});
      }
      return;
    }
    const auto& molecule = reference_.Molecule();
    const auto mol = molecule.View();
    const auto frame = MakeAOFrame(mol, AoRepresentation::kSpherical);
    const auto allocator = budget.GetAllocator();
    const EinsumExecutionPolicy execution{policy.max_threads,
                                          EinsumThreading::kAuto, policy.blas};
    constexpr auto spins = kGeneral ? 2UZ : 1UZ;
    using Half = AO2MOGtoHalfWorkspace<Scalar, spins>;
    const auto select = [&](std::size_t spin) {
      typename Half::Selections selected{};
      for (auto component = 0UZ; component < spins; ++component) {
        auto coefficients = Coefficients(spin, trial);
        if constexpr (kGeneral) {
          coefficients = coefficients.SliceAxis(
              0, NDArraySlice::Range(component * frame.dimension,
                                     (component + 1) * frame.dimension));
        }
        selected[component] = {frame,
                               {reference_.Identity(), 1},
                               coefficients,
                               ActiveOrbitals(spin),
                               kGeneral ? component : spin};
      }
      return selected;
    };
    if (mol.coulomb) {
      for (auto a = 0UZ; a < kChannels; ++a) {
        const auto left = select(a);
        for (auto b = a; b < kChannels; ++b) {
          const auto right = select(b);
          std::array<AO2MORequest<Scalar, Scalar, Scalar, Scalar>, spins>
              requests;
          for (auto i = 0UZ; i < spins; ++i) {
            requests[i] = GeneralAO2MO(left[i], left[i], right[i], right[i]);
          }
          const auto out = eri[a + b];
          Buffer<Scalar> scratch;
          const auto target = [&]() -> NDArray<Scalar, 4> {
            if constexpr (std::same_as<T, Scalar>) {
              return out;
            } else {
              scratch = AllocateSolverBuffer<Scalar>(allocator, out.Size());
              return {scratch.Span(), requests[0].Shape()};
            }
          }();
          AO2MOFittedInto(mol, requests, target, allocator,
                          budget.AvailableBytes(), execution);
          if (!std::same_as<T, Scalar> || scale != 1.) {
            std::transform(target.data(), target.data() + target.Size(),
                           out.data(), [&](Scalar value) {
                             return IntegralValue<T>(Scalar{scale} * value);
                           });
          }
        }
      }
      return;
    }
    GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                       AoRepresentation::kSpherical);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const GtoPlan plan(request, mol, GtoSymmetry::kS1, allocator,
                       budget.AvailableBytes());
    const auto external = plan.ExternalMemory();
    const auto bytes = ArraySizeAdd(external.packing_payload_bytes,
                                    external.batch_payload_bytes);
    auto reservation = molecule.ResourceOwner()->ReserveExternalBytes(bytes);
    ArrayRequire(bytes <= budget.AvailableBytes(), ArrayErrorCode::kWorkspace);
    BudgetAllocator transform_budget(allocator,
                                     budget.AvailableBytes() - bytes);
    const auto work = transform_budget.GetAllocator();
    const auto pairs = PairCount(frame.dimension, PairKind::kSymmetric);
    for (auto a = 0UZ; a < kChannels; ++a) {
      const auto left = select(a);
      const auto m = left[0].columns.size();
      const auto rows = ArrayMultiply(m, m);
      auto half_buffer =
          AllocateSolverBuffer<Scalar>(work, ArrayMultiply(rows, pairs));
      const NDArray<Scalar, 2> half(half_buffer.Span(), {rows, pairs});
      {
        Half transform(plan, mol, left, left, work,
                       transform_budget.AvailableBytes(), 32, 64, execution);
        transform.ReadInto(0, half);
      }
      for (auto b = a; b < kChannels; ++b) {
        const auto right = select(b);
        AO2MOPairWorkspace<Scalar, spins> transform(
            right, right, work, transform_budget.AvailableBytes(), 32, 16);
        const auto out = eri[a + b];
        transform.Execute(
            rows,
            [&](std::size_t row, std::size_t k, std::size_t l,
                NDArray<Scalar, 2> panel) {
              for (auto i = 0UZ; i < panel.shape()[0]; ++i) {
                for (auto j = 0UZ; j < panel.shape()[1]; ++j) {
                  const auto [p, q] = std::minmax(k + i, l + j);
                  panel.At({i, j}) =
                      half.At({row, PairIndex(q, p, PairKind::kSymmetric)});
                }
              }
            },
            [&](std::size_t row, std::size_t r, std::size_t s,
                NDArray<const Scalar, 2> block) {
              for (auto i = 0UZ; i < block.shape()[0]; ++i) {
                for (auto j = 0UZ; j < block.shape()[1]; ++j) {
                  out.At({row / m, row % m, r + i, s + j}) =
                      IntegralValue<T>(Scalar{scale} * block.At({i, j}));
                }
              }
            },
            execution);
      }
    }
  }

  template <class T, class Symmetry = NoSymmetry, class Use>
  void WithSpatialHamiltonian(
      ExecutionContext& context, Use&& use,
      const CITrialOrbitals<Scalar>* trial = nullptr) const {
    trial = trial ? trial : prepared_trial_;
    using Group = typename Symmetry::GroupType;
    constexpr bool kProject = Group::kOrder > 1 && kRestricted && !use_uno &&
                              std::same_as<T, double> &&
                              !requires { Group::kDoubleGroup; };
    std::size_t limit = 0;
    context.Validate([&] {
      const auto& molecule = reference_.Molecule();
      ArrayRequire(
          reference_.Report().converged &&
              !reference_.Report().energy_corrected &&
              reference_.Identity() == hf_.Identity() &&
              reference_.Frame() == hf_.Frame() &&
              molecule.View().state_hash == hf_.Molecule().View().state_hash,
          ArrayErrorCode::kLayout);
      if constexpr (Group::kOrder > 1) {
        const auto group = reference_.PointGroupState();
        ArrayRequire(kProject && !group.Empty() && !group.IsDoubleGroup() &&
                         group.Convention() == Group::kConvention,
                     ArrayErrorCode::kLayout);
      }
      auto live = ArraySizeAdd(reference_.Bytes(), prepared_bytes_);
      if (trial && trial != prepared_trial_) {
        live = ArraySizeAdd(live, trial->Bytes());
      }
      if constexpr (use_uno) {
        live = ArraySizeAdd(live, uno_->Bytes());
      }
      for (const auto& columns : columns_) {
        live = ArraySizeAdd(live, columns.Bytes());
      }
      const auto owner = molecule.ResourceOwner();
      ArrayRequire(owner && live <= context.MemoryLimit(),
                   ArrayErrorCode::kWorkspace);
      limit = std::min(context.MemoryLimit() - live,
                       owner->AvailableBytes(context.MemoryLimit()));
    });
    for (auto spin = 0UZ; spin < kChannels; ++spin) {
      context.Match(ActiveOrbitals(spin), 0, 0);
      context.Match(InactiveOrbitals(spin), 0, 0);
      context.MatchWords(std::array<std::uint64_t, 1>{active_electrons_[spin]});
    }
    BudgetAllocator budget(reference_.Molecule().GetAllocator(), limit);
    constexpr auto count = kUnrestricted ? 3UZ : 1UZ;
    TensorMemoryPlan<T, kChannels + count> layout;
    std::array<NDArray<T, 2>, kChannels> one{};
    std::array<NDArray<T, 4>, count> eri{};
    Buffer<T> values;
    double scale = 1.;
    double core = 0.;
    std::array<CIActiveSpaceIdentity, kChannels> identities{};
    const auto mol = reference_.Molecule().View();
    context.Validate([&] {
      if constexpr (requires { hf_.HamiltonianModel(); }) {
        const auto model = hf_.HamiltonianModel();
        core = SCFClassicalEnergy(mol, model);
        scale = model.CoulombScale();
      } else {
        core = SCFClassicalEnergy(mol);
      }
      BasisHash hash;
      hash.Text("autoqc-spatial-active-hamiltonian-v1");
      if constexpr (kProject) {
        hash.Word(Group::kConvention);
      }
      for (auto value : reference_.Identity()) {
        hash.Byte(value);
      }
      for (auto spin = 0UZ; spin < kChannels; ++spin) {
        const auto coefficients = Coefficients(spin, trial);
        const auto fingerprint = [&](std::span<const std::size_t> columns) {
          BasisHash selection;
          selection.Word(spin);
          selection.Word(columns.size());
          for (auto j : columns) {
            selection.Word(j);
            for (auto i = 0UZ; i < coefficients.shape()[0]; ++i) {
              // Selection identity always carries the imaginary word.
              selection.Scalar(std::complex<double>{coefficients.At({i, j})});
            }
          }
          const auto digest = selection.Finish();
          for (auto byte : digest) {
            hash.Byte(byte);
          }
          return digest;
        };
        identities[spin].orbitals = {fingerprint(ActiveOrbitals(spin)), 1};
        (void)fingerprint(InactiveOrbitals(spin));
        layout.Add(std::array{column_count_[spin], column_count_[spin]});
      }
      for (auto a = 0UZ; a < kChannels; ++a) {
        for (auto b = a; b < kChannels; ++b) {
          layout.Add(std::array{column_count_[a], column_count_[a],
                                column_count_[b], column_count_[b]});
        }
      }
      ArrayRequire(layout.Bytes() <= budget.AvailableBytes(),
                   ArrayErrorCode::kWorkspace);
      values = AllocateSolverBuffer<T>(budget.GetAllocator(), layout.elements);
      const auto hamiltonian = hash.Finish();
      for (auto spin = 0UZ; spin < kChannels; ++spin) {
        const auto n = column_count_[spin];
        one[spin] = {layout.Bind(values.Span(), spin), {n, n}};
        identities[spin] = {reference_.Frame(),
                            {hamiltonian, 1},
                            identities[spin].orbitals,
                            ActiveOrbitals(spin),
                            spin,
                            InactiveOrbitals(spin)};
      }
      for (auto a = 0UZ; a < kChannels; ++a) {
        for (auto b = a; b < kChannels; ++b) {
          const auto m = column_count_[a], n = column_count_[b];
          eri[a + b] = {layout.Bind(values.Span(), kChannels + a + b),
                        {m, m, n, n}};
        }
      }
    });
    std::array<std::uint64_t, sizeof(BasisDigest)> words{};
    std::ranges::copy(identities[0].hamiltonian.identity, words.begin());
    context.MatchWords(words);
    SpatialOneBody(context, budget, one, core, scale, trial);
    context.Validate([&] {
      if (context.Rank() == 0) {
        SpatialTwoBody(eri, budget, context.Policy(), scale, trial);
        if constexpr (kProject) {
          const auto selected = ActiveOrbitals();
          const auto irreps = reference_.PointGroupState().Irreps(0);
          auto labels = AllocateSolverBuffer<std::uint16_t>(
              budget.GetAllocator(), selected.size());
          for (auto i = 0UZ; i < selected.size(); ++i) {
            labels.Span()[i] = as<std::uint16_t>(irreps[selected[i]]);
          }
          CIProjectSpatialPointGroup<Group>(one[0], eri[0], labels.Span());
        }
      }
    });
    if (context.Size() > 1) {
      context.Broadcast(values.Span(), 0);
      context.Broadcast(std::span(&core, 1), 0);
    }
    if constexpr (kUnrestricted) {
      std::forward<Use>(use)(
          CISpatialHamiltonianView<T>{identities,
                                      {one[0].AsConst(), one[1].AsConst()},
                                      {eri[0].AsConst(), eri[2].AsConst()},
                                      eri[1].AsConst(),
                                      ActiveElectrons(),
                                      core});
    } else {
      std::forward<Use>(use)(CIHamiltonianView<T>{
          identities[0], one[0].AsConst(), eri[0].AsConst(), ActiveElectrons(),
          core,
          kRestricted ? CIOrbitalLayout::kInterleavedSpatial
                      : CIOrbitalLayout::kSpinOrbital});
    }
  }

  template <class Symmetry, class Use>
  void WithSpinorHamiltonian(
      ExecutionContext& context, Use&& use,
      const CITrialOrbitals<Scalar>* trial = nullptr) const {
    trial = trial ? trial : prepared_trial_;
    using Input = CIDenseSpinorInput<Representation, Symmetry>;
    std::optional<Input> prepared;
    std::exception_ptr failure;
    try {
      auto local = context.Local();
      if (trial) {
        prepared.emplace(hf_, reference_, InactiveOrbitals(), ActiveOrbitals(),
                         local, *trial);
      } else {
        prepared.emplace(hf_, reference_, InactiveOrbitals(), ActiveOrbitals(),
                         local);
      }
      local.Close();
    } catch (...) {
      failure = std::current_exception();
    }
    context.Validate([&] {
      if (failure) {
        std::rethrow_exception(failure);
      }
    });
    if (trial) {
      std::array<std::uint64_t, sizeof(BasisDigest)> words{};
      std::ranges::copy(prepared->View().identity.hamiltonian.identity,
                        words.begin());
      context.MatchWords(words);
    }
    std::forward<Use>(use)(prepared->View());
  }

  const HF& hf_;
  SCFResult<Scalar> reference_;
  std::array<std::size_t, kChannels> column_count_{}, active_electrons_{};
  std::array<Buffer<std::size_t>, kChannels> columns_;
  const NaturalOrbitals<Scalar>* uno_ = nullptr;
  const CITrialOrbitals<Scalar>* prepared_trial_ = nullptr;
  std::size_t prepared_bytes_ = 0;
};

template <class HF>
CASCI(const HF&, const SCFResult<typename HF::Scalar>&,
      const NaturalOrbitals<typename HF::Scalar>&, CASCIOrbitals)
    -> CASCI<HF, true>;

}  // namespace autoqc
#endif  // AUTOQC_CI_CASCI_HPP
