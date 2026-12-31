#ifndef AUTOQC_MCSCF_MCSCF_HPP
#define AUTOQC_MCSCF_MCSCF_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "ao2mo/plan.hpp"
#include "ci/abelian_space.hpp"
#include "ci/casci.hpp"
#include "ci/csf_space.hpp"
#include "ci/dmrg.hpp"
#include "ci/double_group_space.hpp"
#include "ci/fcisolver.hpp"
#include "ci/integrals.hpp"
#include "ci/orbital_frame.hpp"
#include "ci/rdm.hpp"
#include "ci/sigma.hpp"
#include "ci/space.hpp"
#include "ci/spatial_space.hpp"
#include "ci/stp_sigma.hpp"
#include "mcscf/active.hpp"
#include "mcscf/checkpoint.hpp"
#include "mcscf/integrals.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/reference.hpp"
#include "mcscf/root_overlap.hpp"
#include "mcscf/states.hpp"
#include "mcscf/superci.hpp"
#include "mcscf/wmk.hpp"
#include "mcscf/wmk_model.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "orbitals/prepared.hpp"
#include "scf/iteration.hpp"
#include "scf/soscf.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/combinatorics.hpp"
#include "utils/group_action.hpp"
#include "utils/lapack.hpp"
#include "utils/memory_plan.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/newton.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "utils/threading.hpp"
#include "utils/timer.hpp"
#include "wavefunction.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <core/integral_general.hpp>
#endif

namespace autoqc {

enum class MCSCFAlgorithm : std::uint8_t { kSuperCI, kSuperCIPT, kWMK };
using WMK = std::integral_constant<MCSCFAlgorithm, MCSCFAlgorithm::kWMK>;
template <class A>
concept MCSCFStrategy = std::same_as<A, MCSCFAlgorithm> || std::same_as<A, WMK>;
enum class MCSCFActiveStage : std::uint8_t { kInitial, kTrial, kModel };

struct DMRGSweepReport;

struct MCSCFOptions {
  std::size_t max_cycles = 40, max_backtracks = 10;
  double energy_tolerance = 1e-10, gradient_tolerance = 1e-7;
  std::optional<double> radius = std::nullopt;
  GtoBackend integrals = kGtoBackend;
  // Total target electrons in the fixed spinor Hamiltonian.
  std::optional<std::size_t> fixed_projector_electrons = std::nullopt;
  // Limit per coupled local fit. Long scalar fits can refine their origin.
  std::size_t wmk_microsteps = 12;
  double dmrg_energy_accuracy = 1e-8, dmrg_discarded_weight = 1e-8;
  double dmrg_davidson_threshold = 1e-16;
  bool super_cipt_diis = true;
  bool super_ci_qn = true;
  double super_ci_qn_start_gradient = 1e-4;
  std::optional<double> fixed_ci_restart_gradient = std::nullopt;
  std::size_t fixed_ci_restart_microsteps = 3;
  // Preserve partial aggregate initialization under
  // -Wmissing-field-initializers.
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view restart_checkpoint{};
#if defined(AUTOQC_USE_HDF5)
  const MCSCFCheckpointOutput* checkpoint_output = nullptr;
#endif
  // Optional synchronous observers on the root of the execution context.
  void (*progress)(std::size_t macro, double energy, double energy_change,
                   double gradient_max) = nullptr;
  // The report is null at entry to the native solve.
  void (*dmrg_progress)(MCSCFActiveStage, std::size_t evaluation,
                        std::size_t sector, const DMRGSweepReport*) = nullptr;
};

// Occupied and trial frames, orbital coordinates and mixing histories
// coexist for the entire solve. Variable-lifetime CI and restart data do not.
template <LapackScalar T, std::size_t states = 1>
struct MCSCFMacroPlan {
  using Space = NDArraySpace<T, double>;
  using DIISPlan = MixingWorkspacePlan<Space, Space>;
  struct Dimensions {
    std::size_t orbitals, occupied, active, coordinates, singles;
    // Independent real axes per coordinate in a double-group chart.
    std::size_t reduced_axes = 0;
  };
  static constexpr std::size_t kSlots = 17;
  TensorMemoryPlan<T, kSlots> values;
  TensorMemoryPlan<T, 6> densities;
  TensorMemoryPlan<T, states> members;
  TensorMemoryPlan<T, 2> restart;
  TensorMemoryPlan<T, 3> model;
  std::size_t fock = 0, peak = 0;
  std::size_t indices = 0, bytes = 0;
  Space space{0};
  std::optional<DIISPlan> diis;
  std::optional<SolverWorkspacePlan<Space>> qn;

  // Trial and accepted roots are stored in the unreduced determinant basis.
  // DMRG references have no such bank and must never form these products.
  static constexpr auto Determinants(
      std::size_t active, std::size_t electrons,
      const std::array<MCSCFLevel, states>& levels) {
    std::array<std::size_t, states> sizes{};
    for (auto i = 0UZ; i < states; ++i) {
      if (const auto spin = levels[i].target.twice_spin) {
        ArrayRequire(*spin <= electrons && *spin % 2 == electrons % 2,
                     ArrayErrorCode::kLayout);
        const auto beta = (electrons - *spin) / 2;
        sizes[i] = ArrayMultiply(
            CIDeterminantSpace::Dimension(active, electrons - beta),
            CIDeterminantSpace::Dimension(active, beta));
      } else {
        sizes[i] = CIDeterminantSpace::Dimension(active, electrons);
      }
    }
    return sizes;
  }

  constexpr MemoryFootprint Memory(
      const std::array<std::size_t, states>& sizes) const {
    auto retained = 0UZ;
    for (auto size : sizes) {
      retained = ArraySizeAdd(retained, ArrayMultiply(sizeof(T), size));
    }
    return {retained, ArraySizeAdd(ArrayMultiply(2, retained), peak)};
  }

  static constexpr MCSCFMacroPlan Prepare(Dimensions dims,
                                          MCSCFStrategy auto algorithm,
                                          bool capture,
                                          const MCSCFOptions& options = {},
                                          std::size_t limit = kMaxAllocation) {
    const auto [r, o, a, m, singles, axes] = dims;
    const bool reduced = axes != 0;
    ArrayRequire(a <= o && o <= r && axes <= 2 && (!m || r) &&
                     (reduced ? singles >= m : singles == m),
                 ArrayErrorCode::kShape);
    const bool extrapolate =
        m && algorithm == MCSCFAlgorithm::kSuperCIPT && options.super_cipt_diis;
    const bool secants =
        m && algorithm == MCSCFAlgorithm::kSuperCI && options.super_ci_qn;
    const auto square = ArrayMultiply(r, r);
    const auto mixed = extrapolate || secants ? square : 0UZ;
    const auto previous = secants ? square : 0UZ;
    MCSCFMacroPlan plan;
    // Same order as the structured binding in the orbital driver.
    for (auto length : {square, square, m, m, m, m, m, reduced ? singles : 0UZ,
                        capture ? m : 0UZ, mixed ? m : 0UZ, mixed, mixed, mixed,
                        previous, previous, previous, previous}) {
      plan.values.Add(std::array{length}, alignof(T));
    }
    plan.indices =
        ArraySizeAdd(r, algorithm == MCSCFAlgorithm::kWMK || capture ? m : 0UZ);
    plan.bytes = ArraySizeAdd(plan.values.Bytes(),
                              ArrayMultiply(sizeof(std::size_t), plan.indices));
    plan.bytes = ArraySizeAdd(
        plan.bytes,
        ArrayMultiply(singles,
                      sizeof(MCSCFSingles) +
                          (reduced ? sizeof(MCSCFSinglesLink) : sizeof(int))));
    ArrayRequire(plan.bytes <= limit, ArrayErrorCode::kWorkspace);
    plan.space = Space(mixed);
    if (extrapolate) {
      // The small SVD's minimum workspace is independent of the LAPACK backend.
      plan.diis.emplace(DIISPlan::Prepare(
          plan.space, plan.space, MixingOptions{}.history, limit - plan.bytes,
          kMaxAllocation, true, true, false));
      plan.bytes = ArraySizeAdd(plan.bytes, plan.diis->Bytes());
    } else if (secants) {
      plan.qn.emplace(BFGSWorkspace(plan.space, 6, limit - plan.bytes));
      plan.bytes = ArraySizeAdd(plan.bytes, plan.qn->Bytes());
    }
    for (auto i = 0UZ; i < 3; ++i) {
      plan.densities.Add(std::array{a, a});
      plan.densities.Add(std::array{a, a, a, a});
    }
    if (capture) {
      plan.restart.Add(std::array{a, a});
      plan.restart.Add(std::array{a, a, a, a});
    }
    if (algorithm == MCSCFAlgorithm::kSuperCI) {
      for (auto i = 0UZ; i < states; ++i) {
        plan.members.Add(std::array{a, a});
      }
    }
    const auto pair = plan.densities.counts.back();
    plan.peak = ArraySizeAdd(
        plan.bytes, ArraySizeAdd(plan.densities.Bytes(), plan.members.Bytes()));
    // Mixing temporaries and the last member's 2-RDM are dead during the
    // gradient and singles solve. Keep the two history snapshots separate.
    if (algorithm == MCSCFAlgorithm::kWMK) {
      const auto ro = ArrayMultiply(r, o);
      if (m && ro > pair) {
        plan.fock = ro;
      }
    } else if (m) {
      plan.fock = mixed ? 0UZ : square;
      const auto block = ArrayMultiply(singles, singles);
      const auto scratch = ArrayProduct(std::array{2UZ, a, a});
      for (auto count :
           {block > mixed ? block : 0UZ, block > mixed ? block : 0UZ,
            scratch > pair ? scratch : 0UZ}) {
        plan.model.Add(std::array{count}, alignof(T));
      }
      const auto solver = [&]<bool pt>() {
        if (!reduced) {
          return MCSCFSuperCIWorkspace<T, pt>(m).Bytes();
        }
        const auto count = ArrayMultiply(axes, m);
        return ArraySizeAdd(MCSCFReducedSinglesLayout(count).Bytes(),
                            MCSCFSuperCIWorkspace<double, pt>(count).Bytes());
      };
      const auto solve = algorithm == MCSCFAlgorithm::kSuperCI
                             ? solver.template operator()<false>()
                             : solver.template operator()<true>();
      plan.peak =
          ArraySizeAdd(plan.peak, ArraySizeAdd(plan.model.Bytes(), solve));
    }
    plan.peak = ArraySizeAdd(plan.peak, ArrayMultiply(plan.fock, sizeof(T)));
    ArrayRequire(plan.peak <= limit, ArrayErrorCode::kWorkspace);
    return plan;
  }
  auto Bind(std::span<T> storage) const {
    std::array<std::span<T>, kSlots> views;
    for (auto i = 0UZ; i < views.size(); ++i) {
      views[i] = values.Bind(storage, i);
    }
    return views;
  }
};

template <MCSCFActiveBackend backend, class Group, class Antiunitary>
  requires(backend == MCSCFActiveBackend::kCASSCF ||
           backend == MCSCFActiveBackend::kSTP ||
           backend == MCSCFActiveBackend::kFCI)
struct MCSCFExactSolver {};

template <class Group = NoSymmetry::GroupType,
          class Antiunitary = NoTimeReversalReduction>
using MCSCFSTP = MCSCFExactSolver<MCSCFActiveBackend::kSTP, Group, Antiunitary>;

template <class Group = NoSymmetry::GroupType,
          class Antiunitary = NoTimeReversalReduction>
using MCSCFFCI = MCSCFExactSolver<MCSCFActiveBackend::kFCI, Group, Antiunitary>;

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
template <class Group = NoSymmetry::GroupType,
          class Antiunitary = NoTimeReversalReduction,
          class Solver = std::conditional_t<requires {
            Group::kDoubleGroup;
          }, DMRGSolver<block2::ElemOpTypes::SGF, std::complex<double>>,
                                            DMRGSolver<>>>
struct MCSCFDMRG {
  Solver& solver;
};

template <class Solver>
MCSCFDMRG(Solver&)
    -> MCSCFDMRG<NoSymmetry::GroupType, NoTimeReversalReduction, Solver>;
#endif

template <class HF>
concept MCSCFSpinorReference =
    std::same_as<typename HF::Scalar, std::complex<double>> &&
    requires(const HF& hf) {
      typename HF::Model::Representation;
      hf.HamiltonianModel();
    } &&
    (std::same_as<typename HF::Model::Representation, Spinor2C> ||
     std::same_as<typename HF::Model::Representation, Rkb4C>);

template <class HF, class Group, class Antiunitary>
concept MCSCFSpinorSymmetry =
    MCSCFSpinorReference<HF> &&
    ((std::same_as<Group, NoSymmetry::GroupType> &&
      std::same_as<Antiunitary, NoTimeReversalReduction>) ||
     (requires {
       Group::kDoubleGroup;
       requires std::same_as<
           typename HF::Model::SymmetryType,
           SymmetrySpec<Group, NoSpinRestriction, Antiunitary>>;
     }));

template <class HF, class Group, class Antiunitary = NoTimeReversalReduction,
          MCSCFActiveBackend backend = MCSCFActiveBackend::kCASSCF,
          class DMRG = std::nullptr_t, class Targets = void,
          class Spin = NoSpinRestriction>
  requires(std::same_as<typename HF::Scalar, double> &&
           std::same_as<Antiunitary, NoTimeReversalReduction> &&
           !requires { Group::kDoubleGroup; } &&
           (std::same_as<typename HF::WaveFunctionType, RhfWaveFunction> ||
            std::same_as<typename HF::WaveFunctionType, RohfWaveFunction>)) ||
          MCSCFSpinorSymmetry<HF, Group, Antiunitary>
class MCSCF {
  using T = typename HF::Scalar;
  static constexpr bool kSpatial = std::same_as<T, double>;
  static constexpr bool kDouble = requires { Group::kDoubleGroup; };
  static constexpr bool kDirect = backend == MCSCFActiveBackend::kFCI;
  static constexpr bool kDMRG = backend == MCSCFActiveBackend::kDMRG;
  static_assert(kDMRG == !std::same_as<DMRG, std::nullptr_t>);
  static constexpr bool kFixedSz = [] {
    if constexpr (kDMRG) {
      return kSpatial && !DMRG::kSpinAdapted;
    } else {
      return std::same_as<Spin, FixedSz>;
    }
  }();
  static constexpr bool kTwoComponent = requires {
    requires std::same_as<typename HF::Model::Representation, Spinor2C>;
  };
  static constexpr bool kSpinor = kTwoComponent || requires {
    requires std::same_as<typename HF::Model::Representation, Rkb4C>;
  };
  template <std::size_t n>
  struct RootTraits {
    static constexpr bool kMultistateSpinor =
        kTwoComponent && !kDouble && !kDMRG && n > 1;
    static constexpr bool kCompactKR =
        kTwoComponent && kDouble && !kDMRG && n == 1 && Group::kOrder == 2 &&
        std::same_as<Antiunitary, RequireTimeReversal>;
    static constexpr bool kWideKRExact =
        kTwoComponent && kDouble && !kDirect && !kDMRG && n > 1 && n <= 3 &&
        CIQuaternionGroup<Group>&&
            std::same_as<Antiunitary, RequireTimeReversal>;
    static constexpr bool kSingleC1Spinor =
        !kDouble && Group::kOrder == 1 && n == 1;
    static constexpr bool kPhysicalMPSHoming =
        kDMRG && kTwoComponent &&
        (kSingleC1Spinor || (CIQuaternionGroup<Group> &&
                             std::same_as<Antiunitary, RequireTimeReversal>)) &&
        requires(DMRG& solver, std::span<T> coefficients) {
          DMRG::kDeterminantExpansionSites;
          solver.DeterminantExpansionBytes();
          solver.RootDeterminantsInto(false, 0, nullptr, coefficients);
        };
    static constexpr bool kSingleC1Exact =
        !kDMRG && !kDirect && n == 1 && Group::kOrder == 1 && !kDouble;
    static constexpr bool kSpinorSA = kSpinor && !kDouble && !kDMRG &&
                                      !kDirect && Group::kOrder == 1 && n == 2;
  };
  static_assert(!kFixedSz || (kSpatial && !kDirect));
  using SpatialSpin = std::conditional_t<kFixedSz, FixedSz, FixedTotalSpin>;
  using Symmetry =
      std::conditional_t<kSpatial, SymmetrySpec<Group, SpatialSpin>,
                         SymmetrySpec<Group, NoSpinRestriction, Antiunitary>>;

 public:
  // The orbital lists and HF binding are borrowed through Run. The result
  // owns its selected columns, final MO frame and determinant states.
  template <MCSCFActiveBackend exact_backend = backend>
    requires(backend == exact_backend && !kDMRG)
  MCSCF(const HF& hf, const SCFResult<T>& reference, MCSCFOrbitals orbitals,
        MCSCFExactSolver<exact_backend, Group, Antiunitary> = {})
      : hf_(hf), reference_(reference), orbitals_(orbitals) {}

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  template <class Solver>
    requires std::same_as<DMRG, Solver> &&
                 std::same_as<T, typename Solver::Scalar>
  MCSCF(const HF& hf, const SCFResult<T>& reference, MCSCFOrbitals orbitals,
        MCSCFDMRG<Group, Antiunitary, Solver> active)
      : hf_(hf),
        reference_(reference),
        orbitals_(orbitals),
        dmrg_(&active.solver) {}
#endif

  const HF& MeanField() const& {
    return hf_;
  }

  // Borrow the prepared frame for Run. The returned result owns its final
  // trial frame, even when the first gradient is already converged.
  MCSCF WithInitialOrbitals(const PreparedOrbitals<T>& prepared) const {
    (void)prepared.Trial().Coefficients(reference_);
    const auto closed = prepared.InactiveOrbitals();
    const auto in_closed = [&](std::size_t i) {
      return std::ranges::binary_search(closed, i);
    };
    ArrayRequire(
        std::ranges::equal(orbitals_.active, prepared.ActiveOrbitals()) &&
            ArraySizeAdd(orbitals_.inactive.size(), orbitals_.frozen.size()) ==
                closed.size() &&
            std::ranges::all_of(orbitals_.inactive, in_closed) &&
            std::ranges::all_of(orbitals_.frozen, in_closed),
        ArrayErrorCode::kLayout);
    auto bound = *this;
    bound.initial_ = &prepared;
    return bound;
  }
  MCSCF WithInitialOrbitals(const PreparedOrbitals<T>&&) const = delete;

  template <std::size_t n, MCSCFStrategy A = MCSCFAlgorithm>
  auto Run(const MCSCFStates<n>& targets, A algorithm = MCSCFAlgorithm::kWMK,
           const MCSCFOptions& options = {}) const {
    Runtime runtime;
    ExecutionContext context(runtime);
    auto result = Run(context, targets, algorithm, options);
    context.Close();
    runtime.Shutdown();
    return result;
  }

  template <std::size_t n, MCSCFStrategy A = MCSCFAlgorithm>
  auto Run(ExecutionContext& context, const MCSCFStates<n>& targets,
           A algorithm = MCSCFAlgorithm::kWMK,
           const MCSCFOptions& options = {}) const {
    const Timer<> timer;
    const bool physical_mps_homing = [&] {
      if constexpr (RootTraits<n>::kPhysicalMPSHoming) {
        // shortcut: measured for the lowest C1 root and for quaternion sectors.
        return algorithm == MCSCFAlgorithm::kWMK &&
               (!RootTraits<n>::kSingleC1Spinor ||
                targets.Targets()[0].index == 0) &&
               orbitals_.active.size() <= DMRG::kDeterminantExpansionSites;
      }
      return false;
    }();
    const auto r = reference_.Report().rank;
    // shortcut: calibrated for wide scalar single-root charts. Extend only
    // after checking the wider radius on other orbital and target layouts.
    const bool wide_scalar_wmk = [&] {
      if constexpr (kSpatial && !kDMRG && Group::kOrder == 1 && n == 1) {
        return algorithm == MCSCFAlgorithm::kWMK && r >= 48 && r <= 64 &&
               targets.Targets()[0].index == 0;
      }
      return false;
    }();
    const auto wmk_radius = kTwoComponent ? 1. : (wide_scalar_wmk ? 1.4 : 1.2);
    const auto radius = options.radius.value_or(
        algorithm == MCSCFAlgorithm::kWMK ? wmk_radius : .15);
    const auto restart_gradient = options.fixed_ci_restart_gradient.value_or(
        (algorithm == MCSCFAlgorithm::kWMK && !kDMRG) ||
                (kDouble && physical_mps_homing && orbitals_.active.size() >= 8)
            ? 0.
            : 1e-5);
    bool save_checkpoint = false;
#if defined(AUTOQC_USE_HDF5)
    save_checkpoint = options.checkpoint_output != nullptr;
#endif
    const bool observe_dmrg = kDMRG && options.dmrg_progress != nullptr;
    context.MatchWords(std::array<std::uint64_t, 22>{
        as<std::uint64_t>(as<MCSCFAlgorithm>(algorithm)),
        options.max_cycles,
        options.max_backtracks,
        std::bit_cast<std::uint64_t>(radius),
        std::bit_cast<std::uint64_t>(options.energy_tolerance),
        std::bit_cast<std::uint64_t>(options.gradient_tolerance),
        as<std::uint64_t>(options.integrals),
        options.fixed_projector_electrons.value_or(kMaxAllocation),
        options.wmk_microsteps,
        std::bit_cast<std::uint64_t>(options.dmrg_energy_accuracy),
        std::bit_cast<std::uint64_t>(options.dmrg_discarded_weight),
        std::bit_cast<std::uint64_t>(options.dmrg_davidson_threshold),
        options.super_cipt_diis,
        options.super_ci_qn,
        std::bit_cast<std::uint64_t>(options.super_ci_qn_start_gradient),
        std::bit_cast<std::uint64_t>(restart_gradient),
        options.fixed_ci_restart_microsteps,
        !options.restart_checkpoint.empty(),
        save_checkpoint,
        initial_ != nullptr,
        options.progress != nullptr,
        observe_dmrg});
    context.Match(orbitals_.active, 0, 0);
    context.Match(orbitals_.inactive, 0, 0);
    context.Match(orbitals_.frozen, 0, 0);
    if (initial_) {
      context.MatchWords(std::array<std::uint64_t, 2>{
          initial_->Rank(), initial_->Selection().active_electrons});
    }
    const auto& mol = reference_.Molecule();
    const auto allocator = mol.GetAllocator();
    const auto closed_count =
        ArraySizeAdd(orbitals_.inactive.size(), orbitals_.frozen.size());
    const auto a = orbitals_.active.size(), o = ArraySizeAdd(closed_count, a);
    const auto limit = std::min(context.MemoryLimit(), mol.MaxMemoryBytes());
    const auto reference_bytes =
        ArraySizeAdd(reference_.Bytes(), initial_ ? initial_->Bytes() : 0);
    using MacroPlan = MCSCFMacroPlan<T, n>;
    std::array<std::size_t, n> dimensions{};
    std::array<MCSCFLevel, n> levels{};
    MCSCFResult<n, T> result{
        reference_, {}, {}, closed_count, orbitals_.frozen.size(), {}, {}};
    std::optional<CASCI<HF>> validation;
    std::size_t electrons = 0;
    auto classical = SCFClassicalEnergy(mol.View());
    double coulomb = 1., light_speed = 0.;
    context.Validate([&] {
#if defined(AUTOQC_USE_HDF5)
      ArrayRequire(
          !save_checkpoint ||
              &options.checkpoint_output->session.Context() == &context,
          ArrayErrorCode::kLayout);
#else
      ArrayRequire(options.restart_checkpoint.empty(),
                   ArrayErrorCode::kBackend);
#endif
      if constexpr (kDMRG) {
        ArrayRequire(std::isfinite(options.dmrg_energy_accuracy) &&
                         options.dmrg_energy_accuracy > 0 &&
                         std::isfinite(options.dmrg_discarded_weight) &&
                         options.dmrg_discarded_weight >= 0 &&
                         std::isfinite(options.dmrg_davidson_threshold) &&
                         options.dmrg_davidson_threshold > 0.,
                     ArrayErrorCode::kNumeric);
        static_assert(kSpatial == requires(DMRG& handle, NDArray<T, 2> one,
                                           NDArray<T, 4> two) {
          handle.SpinFreeRDMInto(0, 0, one, two);
        });
      }
      ArrayRequire(algorithm == MCSCFAlgorithm::kSuperCI ||
                       algorithm == MCSCFAlgorithm::kSuperCIPT ||
                       algorithm == MCSCFAlgorithm::kWMK,
                   ArrayErrorCode::kBackend);
      ArrayRequire(
          options.max_cycles > 0 && options.max_backtracks > 0 &&
              (algorithm != MCSCFAlgorithm::kWMK || options.wmk_microsteps) &&
              std::isfinite(radius) && radius > 0 &&
              std::isfinite(options.energy_tolerance) &&
              options.energy_tolerance > 0 &&
              std::isfinite(options.gradient_tolerance) &&
              options.gradient_tolerance > 0,
          ArrayErrorCode::kNumeric);
      if (algorithm == MCSCFAlgorithm::kSuperCI && options.super_ci_qn) {
        ArrayRequire(std::isfinite(options.super_ci_qn_start_gradient) &&
                         options.super_ci_qn_start_gradient > 0.,
                     ArrayErrorCode::kNumeric);
      }
      ArrayRequire(std::isfinite(restart_gradient) && restart_gradient >= 0. &&
                       (restart_gradient == 0. ||
                        options.fixed_ci_restart_microsteps > 0),
                   ArrayErrorCode::kNumeric);
      ArrayRequire(
          reference_.Identity() == hf_.Identity() &&
              reference_.Frame() == hf_.Frame() &&
              mol.View().state_hash == hf_.Molecule().View().state_hash,
          ArrayErrorCode::kLayout);
      const auto indices = ArrayMultiply(o, sizeof(std::size_t));
      ArrayRequire(reference_bytes <= limit &&
                       indices <= limit - reference_bytes &&
                       indices <= mol.AvailableBytes(context.MemoryLimit()),
                   ArrayErrorCode::kWorkspace);
      result.occupied = AllocateSolverBuffer<std::size_t>(allocator, o);
      auto tail =
          std::ranges::copy(orbitals_.frozen, result.occupied.Span().begin())
              .out;
      tail = std::ranges::copy(orbitals_.inactive, tail).out;
      std::ranges::copy(orbitals_.active, tail);
      if (initial_) {
        ValidateCIColumns(orbitals_.active,
                          result.occupied.Span().first(closed_count), r);
        // A fixed spinor projector can target a different charge than the HF
        // reference. Ordinary CASCI would enforce the reference electron count.
        if (options.fixed_projector_electrons) {
          electrons = initial_->Selection().active_electrons;
        } else {
          validation.emplace(hf_, *initial_);
        }
      } else {
        validation.emplace(
            hf_, reference_,
            CASCIOrbitals{orbitals_.active,
                          result.occupied.Span().first(closed_count)});
      }
      if (validation) {
        electrons = validation->ActiveElectrons();
      }
      if (options.fixed_projector_electrons) {
        const auto total = *options.fixed_projector_electrons;
        ArrayRequire(!kSpatial && total >= closed_count && total <= o &&
                         (!initial_ || electrons == total - closed_count),
                     ArrayErrorCode::kLayout);
        electrons = total - closed_count;
      }
      std::uint16_t spin = 0;
      if constexpr (std::same_as<typename HF::WaveFunctionType,
                                 RohfWaveFunction>) {
        const auto alpha = reference_.Occupations(0);
        const auto beta = reference_.Occupations(1);
        spin = as<std::uint16_t>(std::ranges::count(alpha, 1.) -
                                 std::ranges::count(beta, 1.));
      }
      levels = MCSCFLevels<Symmetry, kSpatial>(targets, electrons, spin);
      if constexpr (!kDMRG) {
        dimensions = MacroPlan::Determinants(a, electrons, levels);
      }
      if constexpr (requires { hf_.HamiltonianModel(); }) {
        const auto model = hf_.HamiltonianModel();
        classical = SCFClassicalEnergy(mol.View(), model);
        if constexpr (kSpatial || kTwoComponent) {
          coulomb = model.CoulombScale();
        } else if constexpr (std::same_as<typename HF::Model::Representation,
                                          Rkb4C>) {
          coulomb = MCSCFFittedDiracScale(mol.View(), model);
          light_speed = HF::Model::kDiracOptions.light_speed;
        }
      }
    });
    result.active_electrons = electrons;
    result.active_backend = backend;
    if constexpr (kFixedSz) {
      result.ci_basis = MCSCFCIBasis::kSz;
    }
    result.integral_backend = options.integrals;
    result.light_speed = light_speed;
    validation.reset();
    std::array<std::uint64_t, 4 * n + 2> target_words{};
    for (auto i = 0UZ; i < n; ++i) {
      const auto& level = levels[i];
      target_words[4 * i] = level.target.irrep;
      target_words[4 * i + 1] = level.target.index;
      target_words[4 * i + 2] = level.target.twice_spin.value_or(0);
      target_words[4 * i + 3] =
          std::bit_cast<std::uint64_t>(level.member_weight);
    }
    target_words[4 * n] = as<std::uint64_t>(backend);
    target_words[4 * n + 1] = as<std::uint64_t>(result.ci_basis);
    context.MatchWords(target_words);
    const auto sector = [&](std::size_t i, std::size_t j) {
      return levels[i].target.irrep == levels[j].target.irrep &&
             levels[i].target.twice_spin == levels[j].target.twice_spin;
    };
    std::array<std::size_t, n> slots{};
    std::size_t sector_count = 0;
    if constexpr (kDMRG || n > 1) {
      for (auto i = 0UZ; i < n; ++i) {
        auto first = 0UZ;
        while (first < i && !sector(i, first)) {
          ++first;
        }
        slots[i] = first < i ? slots[first] : sector_count++;
      }
    }
    if constexpr (kDMRG) {
      dmrg_->PrepareSectors(sector_count, context);
    }
    // Occupied labels are already live on the owner. Charge them once
    // against the method cap as well, before agreeing on the work budget.
    const auto available =
        std::min(limit - reference_bytes - result.occupied.Bytes(),
                 mol.AvailableBytes(context.MemoryLimit()));
    BudgetAllocator work(allocator, context.MinCount(available));
    BudgetAllocator<>::Reservation external;
    if constexpr (kDMRG) {
      auto rdm = 1UZ;
      for (auto degree = 0; degree < 4; ++degree) {
        rdm = ArrayMultiply(rdm, a);
      }
      const auto external_bytes =
          ArraySizeAdd(dmrg_->StackBytes(), ArrayMultiply(rdm, sizeof(T)));
      auto admission = work.ReserveBytes(external_bytes);
      context.Require(bool(admission), ArrayErrorCode::kWorkspace);
      external = std::move(admission).Value();
    }
    std::array<Buffer<T>, n> trial_coefficients;
    MacroInput<n, A> input{
        *this,          context, algorithm,          options,
        result,         levels,  dimensions,         slots,
        sector_count,   work,    trial_coefficients, classical,
        coulomb,        radius,  restart_gradient,   physical_mps_homing,
        wide_scalar_wmk};
    std::size_t retained_bytes = 0;
    if constexpr (!kDMRG) {
      context.Validate([&] {
        const auto minimum =
            MacroPlan::Prepare({r, o, a, 0, 0}, algorithm, false, options)
                .Memory(dimensions);
        minimum.Require(work.AvailableBytes());
        retained_bytes = 2 * minimum.resident;
        for (auto i = 0UZ; i < n; ++i) {
          const auto d = dimensions[i];
          result.coefficients[i] = AllocateSolverBuffer<T>(allocator, d);
          trial_coefficients[i] = AllocateSolverBuffer<T>(allocator, d);
        }
      });
    }
    auto retain = work.ReserveBytes(retained_bytes);
    context.Require(bool(retain), ArrayErrorCode::kWorkspace);
    WithMCSCFOrbitalChart<Symmetry>(
        reference_, orbitals_, work.GetAllocator(), work.AvailableBytes(),
        [&](const auto& chart, auto partition) {
          using Chart = std::remove_cvref_t<decltype(chart)>;
          MacroIteration<n, A, Chart>(input, chart, partition).Optimize();
        },
        light_speed);
    if constexpr (kDMRG) {
      result.native_mps_version = dmrg_->CaptureAcceptedMPSVersion();
      result.native_mps_frame = MCSCFMPSFrameIdentity(result);
    }
#if defined(AUTOQC_USE_HDF5)
    if (save_checkpoint) {
      const auto& output = *options.checkpoint_output;
      trial_coefficients = {};
      if constexpr (kDMRG) {
        output.path =
            SaveMCSCFCheckpoint(output.session, result, output.name,
                                output.generation, output.io_bytes, dmrg_);
      } else {
        output.path = SaveMCSCFCheckpoint(output.session, result, output.name,
                                          output.generation, output.io_bytes);
      }
    }
#endif
    result.peak_scratch_bytes = work.Stats().peak_bytes;
    result.native_reservation_bytes = external.Bytes();
    const auto elapsed = timer.Elapsed();
    result.wall_seconds = elapsed.wall;
    result.cpu_seconds = elapsed.cpu;
    return result;
  }

 private:
  // Admission and the macro iterations share the same target ordering and rank
  // layout.
  template <std::size_t n, MCSCFStrategy A>
  struct MacroInput {
    const MCSCF& driver;
    ExecutionContext& context;
    A algorithm;
    const MCSCFOptions& options;
    MCSCFResult<n, T>& result;
    const std::array<MCSCFLevel, n>& levels;
    const std::array<std::size_t, n>& dimensions;
    const std::array<std::size_t, n>& slots;
    std::size_t sector_count;
    BudgetAllocator<>& work;
    std::array<Buffer<T>, n>& trial_coefficients;
    double classical, coulomb, radius, restart_gradient;
    bool physical_mps_homing, wide_scalar_wmk;
    const Mole& mol = driver.reference_.Molecule();
    const std::size_t a = driver.orbitals_.active.size();
    const std::size_t electrons = result.active_electrons;
    // An odd-electron spinor may have a degenerate partner in this sector.
    const bool ground = RootTraits<n>::kSingleC1Exact &&
                        algorithm == MCSCFAlgorithm::kWMK &&
                        levels[0].target.index == 0;
    const bool even_spinor = kSpinor && ground && electrons % 2 == 0;
    const bool fitted_spinor_ground = even_spinor && mol.View().coulomb;
    const bool spinor_fit = fitted_spinor_ground && a >= 8 && a <= 16 &&
                            dimensions[0] > kMCSCFDenseSpinorLimit;
    const bool fitted_sa =
        RootTraits<n>::kSpinorSA && mol.View().coulomb && electrons % 2 &&
        algorithm == MCSCFAlgorithm::kWMK && a >= 8 && a <= 16 &&
        levels[0].target.index == 0 && levels[n - 1].target.index == 1 &&
        levels[0].member_weight == levels[n - 1].member_weight;
    const bool dense_sa = fitted_sa && dimensions[0] <= kMCSCFDenseSpinorLimit;
    const bool scalar_fit =
        kSpatial && ground && backend == MCSCFActiveBackend::kCASSCF;
    // At most 1764 singlet CSFs in eight orbitals. The graph action has
    // only one row worker here, so share the converged root once.
    const bool compact_graph =
        scalar_fit && !kFixedSz && a <= 8 && levels[0].target.twice_spin == 0;
    bool CompactSectorOwners() const {
      if constexpr (RootTraits<n>::kSingleC1Exact) {
        // Compact fitted spinor sectors also spend more on Davidson
        // reductions than on sharing one converged root with a peer.
        const auto spinor_limit = context.Size() > context.MaxNodeSize() ||
                                          (context.Size() == 2 && spinor_fit)
                                      ? 1024UZ
                                      : kMCSCFDenseSpinorLimit;
        return context.Size() > 1 && algorithm == MCSCFAlgorithm::kWMK &&
               levels[0].target.index == 0 &&
               (compact_graph ||
                dimensions[0] <= (kSpatial ? 512UZ : spinor_limit));
      }
      if constexpr ((RootTraits<n>::kMultistateSpinor ||
                     RootTraits<n>::kSpinorSA) &&
                    !kDirect) {
        if (!RootTraits<n>::kMultistateSpinor && !fitted_sa) {
          return false;
        }
        // The threaded CI action can hold this sector on one owner.
        return algorithm == MCSCFAlgorithm::kWMK && sector_count == 1 &&
               context.Size() == 2 && a <= 16 &&
               !context.MaxCount(ThreadingFor(context.Policy()).outer_threads <
                                 4);
      }
      if constexpr (kSpatial && !kDMRG && n > 1) {
        // shortcut: calibrated on two compact scalar sectors on four cores.
        return a == 6 && sector_count == 2 && context.Size() == 4 &&
               context.MaxNodeSize() == 4 &&
               std::ranges::max(dimensions) <= 512 &&
               !context.MaxCount(context.Policy().max_threads != 1);
      }
      return false;
    }
    bool compact_sector_owners = CompactSectorOwners();
  };

  template <std::size_t n, MCSCFStrategy A, class Chart>
  struct MacroIteration {
    using MacroPlan = MCSCFMacroPlan<T, n>;
    using MixingSpace = typename MacroPlan::Space;
    using Model = MCSCFWMKModel<kSpatial, T, Chart,
                                RootTraits<n>::kSingleC1Exact &&
                                    backend == MCSCFActiveBackend::kCASSCF>;

    MacroIteration(MacroInput<n, A>& input, const Chart& coordinates,
                   std::span<MCSCFOrbital> roles)
        : run(input), chart(coordinates), partition(roles) {}

    MacroInput<n, A>& run;
    const Chart& chart;
    std::span<MCSCFOrbital> partition;
    ExecutionContext& context = run.context;
    MCSCFResult<n, T>& result = run.result;
    const MCSCFOptions& options = run.options;
    const std::array<MCSCFLevel, n>& levels = run.levels;
    const std::array<std::size_t, n>& dimensions = run.dimensions;
    const SCFResult<T>& reference = run.driver.reference_;
    const Mole& mol = run.mol;
    BudgetAllocator<>& work = run.work;
    const Allocator resource = work.GetAllocator();
    const Allocator allocator = mol.GetAllocator();
    const std::span<std::size_t> occupied = result.occupied.Span();
    const std::size_t r = reference.Report().rank, m = chart.Coordinates();
    const std::size_t closed_count = result.closed, a = run.a,
                      o = occupied.size();
    const std::size_t electrons = run.electrons;
    const double radius = run.radius;
    // A nearly flat spinor rotation can reduce the SA gradient slowly
    // after the energy reaches roundoff. Keep the physical tolerances.
    const double noise_progress = run.fitted_sa ? .999 : .8;
    double restart_window = run.restart_gradient;
    std::optional<MacroPlan> macro;
    Buffer<T> orbital, restart_density, origin_density;
    AO2MODataVersion density_frame{};
    double restart_reduction = 0.;
    Buffer<std::size_t> indices;
    std::span<std::size_t> mapping, wmk_indices;
    Buffer<std::byte> mix_storage;
    std::optional<MixingWorkspace<MixingSpace, MixingSpace>> diis;
    std::optional<SolverWorkspace<MixingSpace>> qn;
    std::size_t internal_count = 0;
    Buffer<MCSCFSingles> singles;
    Buffer<MCSCFSinglesLink> links;
    Buffer<int> signs;
    std::span<T> rotation, next, coupling, direction, step, trial_coupling,
        trial_direction, physical_gradient, restart_direction, mix_direction,
        mix_local, mix_temp, mix_error, prev_basis, prev_error, qn_secant,
        qn_base;
    MixingHistory history;
    BFGSHistory secants;
    // C1 keeps the CI row order across macro frames. Retain only
    // guesses, never a root identity or a Hamiltonian image.
    std::array<MCSCFModelRitz<T>, kDMRG ? 0 : n> ritz;
    MCSCFCSFExpansion expansion;
    Buffer<double> resident_coulomb;
    Buffer<T> wmk_trial_origin;
    const A algorithm = run.algorithm;
    bool restart_enabled = m && run.restart_gradient > 0.;
    bool have_previous = false;
    [[maybe_unused]] std::array<MCSCFCISearch, kDMRG ? 0 : n> ci_search{};
    // The normal-ordered Hamiltonian and generalized Fock are linear in
    // the mixed integrals. Sum those small results instead of OOON.
    const bool additive = context.Size() > 1 && mol.View().coulomb&& o != 0;
    bool accepted_refit = false;
    bool carry_ritz = false, cache_expansion = false;
    bool cross_node = false, compact_spatial_ci = false,
         compact_scalar_fit = false;
    bool compact_kr_fit = false, compact_kr_owner = false;
    bool wide_kr_stp = false, wide_kr_owner = false;
    bool compact_spatial_physical_owner = false, large_owner_fit = false;
    bool joint_scalar_fit = false, joint_spinor_fit = false;

    bool SameSector(std::size_t i, std::size_t j) const {
      return run.slots[i] == run.slots[j];
    }

    std::size_t MethodLimit() const {
      return reference.Bytes() + work.AvailableBytes();
    }

    std::size_t CIGroups(const ExecutionContext& active_context) const {
      if constexpr (!kDMRG && n > 1) {
        // shortcut: subgroup setup is measured from six active orbitals.
        // Keep small sectors together until their setup cost is characterized.
        if (a >= 6 && run.sector_count > 1) {
          return std::min(run.sector_count,
                          as<std::size_t>(active_context.Size()));
        }
      }
      return 1UZ;
    }

    NDArray<T, 2> Matrix(std::span<T> buffer) const {
      return NDArray<T, 2>(buffer, {r, r});
    }

    bool UseSpatialPairs(std::size_t electronic) const {
      return kSpatial && electronic <= 2 * Model::kActivePairLimit &&
             o <= Model::kActivePairLimit / 2;
    }

    void Prepare() {
      auto singles_count = m;
      if constexpr (kDouble) {
        singles_count = 0;
        for (auto k = 0UZ; k < m; ++k) {
          singles_count = ArraySizeAdd(singles_count, chart.RotationMembers(k));
        }
      }
      context.Validate([&] {
        constexpr auto axes = [] {
          if constexpr (kDouble) {
            return Chart::kRealCoordinates ? 1UZ : 2UZ;
          } else {
            return 0UZ;
          }
        }();
        macro.emplace(MacroPlan::Prepare({r, o, a, m, singles_count, axes},
                                         algorithm, restart_enabled, options,
                                         work.AvailableBytes()));
        orbital = AllocateSolverBuffer<T>(resource, macro->values.elements);
        indices = AllocateSolverBuffer<std::size_t>(resource, macro->indices);
        mapping = indices.Span().first(r);
        wmk_indices = indices.Span().subspan(r);
        singles = AllocateSolverBuffer<MCSCFSingles>(resource, singles_count);
        if constexpr (kDouble) {
          links =
              AllocateSolverBuffer<MCSCFSinglesLink>(resource, singles_count);
        } else {
          signs = AllocateSolverBuffer<int>(resource, m);
        }
        if (macro->diis) {
          auto storage = macro->diis->Allocate(resource);
          ArrayRequire(bool(storage), ArrayErrorCode::kWorkspace);
          mix_storage = std::move(storage).Value();
          diis.emplace(*macro->diis, macro->space, macro->space,
                       mix_storage.Span());
        } else if (macro->qn) {
          mix_storage =
              AllocateSolverBuffer<std::byte>(resource, macro->qn->Bytes());
          qn.emplace(*macro->qn, macro->space, mix_storage.Span());
        }
        if (algorithm == MCSCFAlgorithm::kWMK || restart_enabled) {
          auto external = m;
          for (auto k = 0UZ; k < m; ++k) {
            const auto [p, q] = [&] {
              if constexpr (kDouble) {
                return chart.RotationPair(k, 0);
              } else {
                return chart.Pairs()[k];
              }
            }();
            if (partition[p] == MCSCFOrbital::kExternal ||
                partition[q] == MCSCFOrbital::kExternal) {
              wmk_indices[--external] = k;
            } else {
              wmk_indices[internal_count++] = k;
            }
          }
          std::ranges::reverse(wmk_indices.subspan(internal_count));
        }
        std::ranges::fill(mapping, o);
        for (auto p = 0UZ; p < o; ++p) {
          mapping[occupied[p]] = p;
        }
        const auto append = [&](auto i, auto p, auto q) {
          const bool forward = partition[p] == MCSCFOrbital::kInactive ||
                               partition[q] == MCSCFOrbital::kExternal;
          singles.Span()[i] = forward ? MCSCFSingles{q, p} : MCSCFSingles{p, q};
          return forward;
        };
        for (auto k = 0UZ, i = 0UZ; k < m; ++k) {
          if constexpr (kDouble) {
            for (auto row = 0UZ; row < chart.RotationMembers(k); ++row, ++i) {
              const auto [p, q] = chart.RotationPair(k, row);
              const auto forward = append(i, p, q);
              const auto oriented = [&](T unit) {
                const auto value = chart.RotationValue(k, row, unit);
                return forward ? value : -std::conj(value);
              };
              T imaginary{};
              if constexpr (!std::remove_cvref_t<
                                decltype(chart)>::kRealCoordinates) {
                imaginary = oriented(T(0., 1.));
              }
              links.Span()[i] = {k, oriented(T{1}).real(), imaginary.imag()};
            }
          } else {
            const auto [p, q] = chart.Pairs()[k];
            signs.Span()[k] = append(k, p, q) ? 1 : -1;
          }
        }
      });
      std::apply(
          [&](auto... views) {
            std::tie(rotation, next, coupling, direction, step, trial_coupling,
                     trial_direction, physical_gradient, restart_direction,
                     mix_direction, mix_local, mix_temp, mix_error, prev_basis,
                     prev_error, qn_secant, qn_base) = std::tie(views...);
          },
          macro->Bind(orbital.Span()));
      if (run.driver.initial_) {
        CopyInto(run.driver.initial_->Rotation(), Matrix(rotation));
      } else {
        FillInto(Matrix(rotation), T{});
        for (auto p = 0UZ; p < r; ++p) {
          Matrix(rotation).At({p, p}) = 1.;
        }
      }
      carry_ritz =
          run.scalar_fit && a <= (kFixedSz ? 8UZ : 10UZ) && m &&
          options.max_cycles && context.AgreePrepared([&] {
            return dimensions[0] <= work.AvailableBytes() / sizeof(T) / 128;
          });
      cache_expansion = carry_ritz && !kFixedSz && !run.compact_sector_owners &&
                        dimensions[0] >= 1024 &&
                        context.Size() == context.NodeSize();
      compact_spatial_ci = [&] {
        if constexpr (kSpatial && !kDMRG && n <= 4) {
          const auto fits = [&](std::size_t capacity) {
            return std::ranges::max(dimensions) <= capacity;
          };
          if (fits(512)) {
            return true;
          }
          if constexpr (Group::kOrder > 1 && !kFixedSz) {
            // RDM and homing scratch still depend on the unprojected size.
            if (o <= 16 && fits(4096)) {
              return context.AgreePrepared([&] {
                std::array<std::uint16_t, 16> labels{};
                const auto mo = reference.PointGroupState().Irreps(0);
                using Abelian = CIAbelianDeterminantSpace<Group>;
                auto frozen = Group::kIdentity;
                for (auto j = 0UZ; j < closed_count; ++j) {
                  const auto label = as<std::uint16_t>(mo[occupied[j]]);
                  frozen =
                      Abelian::Product(frozen, Abelian::Product(label, label));
                }
                for (auto j = 0UZ; j < a; ++j) {
                  labels[j] = as<std::uint16_t>(mo[occupied[closed_count + j]]);
                }
                try {
                  return std::ranges::all_of(levels, [&](const auto& level) {
                    const auto irrep = Abelian::Product(level.target.irrep,
                                                        Group::Dual(frozen));
                    const CISpinCSFSpace<Group> basis(
                        a, electrons, *level.target.twice_spin,
                        std::span(labels).first(a), irrep, resource);
                    return basis.Dimension() <= 512;
                  });
                } catch (const std::bad_alloc&) {
                  return false;
                }
              });
            }
          }
        }
        return false;
      }();
      if constexpr (!kDMRG && ((kSpatial && n == 1) || kTwoComponent)) {
        const auto aos = reference.Frame().dimension / (kTwoComponent ? 2 : 1);
        const bool iterative =
            algorithm == MCSCFAlgorithm::kWMK && options.max_cycles && m;
        const bool reuse =
            kTwoComponent
                ? iterative && aos >= 24
                : o <= 16 && aos <= 128 && levels[0].target.index == 0 &&
                      ((run.scalar_fit && iterative && aos >= 24) ||
                       (compact_spatial_ci && aos >= 48 &&
                        (aos <= 64 || iterative)));
        if (!mol.View().coulomb && run.coulomb != 0. && reuse &&
            (options.integrals == GtoBackend::kLibcint ||
             options.integrals == GtoBackend::kMd)) {
          const auto pairs = PairCount(aos, PairKind::kSymmetric);
          const auto bytes =
              ArrayMultiply(ArrayMultiply(pairs, pairs), sizeof(double));
          if (context.AgreePrepared(
                  [&] { return bytes <= work.AvailableBytes() / 8; })) {
            try {
              resident_coulomb = MCSCFPrepareSphericalCoulomb(
                  mol, options.integrals, pairs, work, context, true);
            } catch (const ArrayError& error) {
              if (error.Code() != ArrayErrorCode::kWorkspace) {
                throw;
              }
            }
          }
        }
      }
      cross_node = context.MaxNodeSize() < context.Size();
      // shortcut: the compact route is calibrated on single-root C1*.
      compact_kr_fit = RootTraits<n>::kCompactKR && r <= 32 &&
                       m <= kMCSCFWMKCompleteLimit / 2 &&
                       algorithm == MCSCFAlgorithm::kWMK;
      const auto ranks = context.Size();
      // The replicated compact problem is cheaper on one owner at these
      // rank counts, including layouts within one node.
      compact_kr_owner = compact_kr_fit && (ranks == 2 || ranks == 4);
      // shortcut: owner-local CI has been measured on low odd quaternion
      // levels with a CAS no larger than (7,16).
      wide_kr_stp =
          RootTraits<n>::kWideKRExact && r >= 64 &&
          m <= kMCSCFWMKExtendedLimit && a <= 16 && electrons % 2 == 1 &&
          std::min(electrons, a - electrons) <= 7 &&
          std::ranges::all_of(
              levels, [](const auto& level) { return level.target.index < 3; });
      wide_kr_owner =
          wide_kr_stp &&
          (cross_node ? ranks == 2 || (ranks == 4 && context.MaxNodeSize() == 2)
                      : ranks == 2 && !context.MaxCount(
                                          context.Policy().mode !=
                                              ExecutionMode::kOuterParallel ||
                                          context.Policy().max_threads != 2));
      // shortcut: measured on low-root projected scalar FCI and STP
      // sectors. Extend admission once other sizes are characterized.
      compact_scalar_fit =
          kSpatial && !kDMRG && Group::kOrder > 1 && n == 1 &&
          levels[0].target.index == 0 && compact_spatial_ci && r >= 48 &&
          r <= 64 && a >= 8 && m > kMCSCFWMKSubspace &&
          m <= kMCSCFWMKCompleteLimit && internal_count && internal_count < m &&
          algorithm == MCSCFAlgorithm::kWMK;
      compact_spatial_physical_owner = [&] {
        if constexpr (kSpatial && !kDMRG && n <= 4) {
          if (cross_node ||
              (!kDirect && compact_scalar_fit && ranks == 2 &&
               !context.MaxCount(context.Policy().max_threads != 2))) {
            return compact_spatial_ci;
          }
          if constexpr (kDirect && n == 1) {
            // Avoid reducing the unprojected determinant vector at each
            // Davidson iteration when its projected sector is compact.
            return ranks == 2 && algorithm != MCSCFAlgorithm::kWMK &&
                   levels[0].target.index == 0 && compact_spatial_ci &&
                   dimensions[0] > 512;
          }
        }
        return false;
      }();
      large_owner_fit = [&] {
        if constexpr (kSpatial && !kDMRG && Group::kOrder == 1 && n == 1) {
          return algorithm == MCSCFAlgorithm::kWMK &&
                 m > kMCSCFWMKExtendedLimit && m <= 1024 &&
                 levels[0].target.index == 0 && dimensions[0] <= 512 &&
                 (cross_node ||
                  (run.wide_scalar_wmk && context.Size() == 2 &&
                   !context.MaxCount(context.Policy().max_threads != 2)));
        }
        return false;
      }();
      joint_scalar_fit = run.scalar_fit && internal_count < m &&
                         (r <= Model::kActivePairLimit || UseSpatialPairs(r));
      joint_spinor_fit =
          (run.spinor_fit ||
           ((RootTraits<n>::kMultistateSpinor || run.fitted_sa) &&
            m > kMCSCFWMKCompleteLimit) ||
           (RootTraits<n>::kWideKRExact && m > kMCSCFWMKExtendedLimit)) &&
          internal_count < m;
    }

    bool WithRitz(ExecutionContext& team, bool& use, auto&& solve) {
      try {
        return solve(use);
      } catch (const ArrayError& error) {
        if (!use || error.Code() != ArrayErrorCode::kWorkspace ||
            !team.MaxCount(
                std::ranges::any_of(ritz, &MCSCFModelRitz<T>::HasStorage))) {
          throw;
        }
        // Retry the same Hamiltonian without the optional vectors.
        ritz = {};
        use = false;
        return solve(false);
      }
    }

    void FinishActive(bool accept, bool clear_model = false) {
      if constexpr (kDMRG) {
        for (auto slot = 0UZ; slot < run.sector_count; ++slot) {
          run.driver.dmrg_->SelectSector(slot);
          if (run.driver.dmrg_->HasTrial()) {
            if (accept) {
              run.driver.dmrg_->AcceptTrial();
            } else {
              run.driver.dmrg_->RejectTrial();
            }
          }
          if (clear_model) {
            run.driver.dmrg_->ClearModel();
          }
        }
      } else {
        for (auto& bank : ritz) {
          bank.Finish(accept);
        }
      }
    }

    bool SolveActive(ExecutionContext& ci_context, AO2MODataVersion version,
                     double core, auto cross, auto& reports, auto& coefficients,
                     const auto& one, const auto& two, auto save_member,
                     std::span<T> member_storage,
                     [[maybe_unused]] MCSCFActiveStage stage,
                     [[maybe_unused]] bool use_ritz) {
      ++result.active_evaluations;
      bool valid = true;
      const auto groups = CIGroups(ci_context);
      Buffer<std::uint16_t> labels;
      if constexpr (kSpatial) {
        ci_context.Validate([&] {
          const bool fold_pairs = run.scalar_fit && !kFixedSz;
          if (fold_pairs) {
            const auto h = one(0);
            for (auto i = 0UZ; i < a; ++i) {
              for (auto j = 0UZ; j <= i; ++j) {
                CINativeHermitianEntries(h.At({i, j}), h.At({j, i}), true);
              }
            }
          } else {
            CIProjectNativeMatrix(one(0));
          }
          MCSCFProjectRealERI(two(1), fold_pairs);
          // Fixed-Sz CI labels both spin strings. DMRG uses one spatial
          // site.
          constexpr auto copies =
              kFixedSz && !kDMRG && Group::kOrder > 1 ? 2UZ : 1UZ;
          labels = AllocateSolverBuffer<std::uint16_t>(
              resource, ArrayMultiply(copies, o));
          if constexpr (Group::kOrder == 1) {
            std::ranges::fill(labels.Span(), std::uint16_t{});
          } else {
            const auto group = reference.PointGroupState();
            const auto ids =
                labels.Span().subspan((copies - 1) * closed_count, o);
            for (auto p = 0UZ; p < o; ++p) {
              ids[p] = as<std::uint16_t>(group.Irreps(0)[occupied[p]]);
            }
            CIProjectSpatialPointGroup<Group>(one(0), two(1),
                                              ids.subspan(closed_count));
            if constexpr (copies == 2) {
              std::ranges::copy(ids.first(closed_count), labels.Span().begin());
              std::ranges::copy(ids.last(a), labels.Span().last(a).begin());
            }
          }
        });
      } else {
        ci_context.Validate([&] {
          CIProjectNativeMatrix(one(0));
          MCSCFProjectSpinorERI(two(1));
        });
      }
      FillInto(one(2), T{});
      FillInto(two(3), T{});
      const auto projection = [&] {
        if constexpr (kSpatial) {
          return CIProjection::kNone;
        } else if constexpr (std::same_as<typename HF::Model::Representation,
                                          Rkb4C>) {
          return CIProjection::kDiracNoPair;
        } else {
          return CIProjection::kNativeSpinor;
        }
      }();
      const CIActiveSpaceIdentity identity{reference.Frame(),
                                           version,
                                           version,
                                           occupied.subspan(closed_count),
                                           0,
                                           occupied.first(closed_count),
                                           projection,
                                           mol.View().state_hash};
      // Keep the large closed-shell constant out of the spinor
      // eigensolve. It cancels in residuals, gaps and root tracking.
      const auto origin =
          kSpinor && backend == MCSCFActiveBackend::kCASSCF ? core : 0.;
      const CIHamiltonianView<T> input{
          identity,
          one(0).AsConst(),
          two(1).AsConst(),
          electrons,
          core - origin,
          kSpatial ? CIOrbitalLayout::kInterleavedSpatial
                   : CIOrbitalLayout::kSpinOrbital};
      using Sectors =
          std::conditional_t<kDouble, MCSCFSpinorSectors<Symmetry, backend>,
                             std::nullptr_t>;
      std::optional<Sectors> sectors;
      if constexpr (kDouble) {
        ci_context.Validate([&] {
          sectors.emplace(input, reference.PointGroupState(), resource);
        });
      }
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
      if constexpr (kDMRG) {
        double rotation_bound = 0.;
        if (cross.Size()) {
          ci_context.Validate([&] {
            auto factors = AllocateSolverBuffer<T>(resource, cross.Size());
            rotation_bound = MCSCFActiveOverlapError<kSpatial>(
                cross, NDArray<T, 2>(factors.Span(), {o, o}), closed_count,
                electrons);
          });
        }
        for (auto first = 0UZ; first < n && valid; ++first) {
          const auto earlier = std::span(run.slots).first(first);
          if (std::ranges::find(earlier, run.slots[first]) != earlier.end()) {
            continue;
          }
          auto roots = 0UZ;
          for (auto i = first; i < n; ++i) {
            if (SameSector(first, i)) {
              roots = std::max(roots, levels[i].target.index + 1);
            }
          }
          run.driver.dmrg_->SelectSector(run.slots[first]);
          const auto site_charges = [&]() -> std::span<const std::uint16_t> {
            if constexpr (kSpatial) {
              return labels.Span().subspan(closed_count);
            } else if constexpr (kDouble) {
              return sectors->DMRGSiteCharges();
            } else {
              return {};
            }
          }();
          const auto charge = [&] {
            if constexpr (kDouble) {
              return sectors->DMRGCharge(levels[first].target.irrep);
            } else {
              return levels[first].target.irrep;
            }
          }();
          int row_swap_sign = 0;
          if constexpr (CIQuaternionGroup<Group>) {
            if (electrons % 2 == 0) {
              row_swap_sign = CIDoubleGroupDeterminantSpace<Group>::RowSwapSign(
                  levels[first].target.irrep);
              ci_context.Validate([&] {
                ArrayRequire(
                    sectors->DMRGParentRootCapacity(charge, row_swap_sign,
                                                    roots, resource) == roots,
                    ArrayErrorCode::kBounds);
              });
            }
          }
          std::optional<MonomialAntiunitaryAction> reversal;
          auto native_roots = roots;
          bool complete_spectrum = false;
          if constexpr (kDouble && !CIQuaternionGroup<Group> &&
                        std::same_as<Antiunitary, RequireTimeReversal>) {
            const auto& level = levels[first];
            if (level.multiplicity == 2 &&
                level.target.irrep == level.partner_irrep) {
              ci_context.Validate([&] {
                reversal.emplace(sectors->ActiveTimeReversal());
                for (auto p = 0UZ; p < a; ++p) {
                  ArrayRequire(reversal->Destinations()[p] == (p ^ 1UZ) &&
                                   site_charges[p] == site_charges[p ^ 1UZ],
                               ArrayErrorCode::kLayout);
                }
                const auto cap = ArrayMultiply(2UZ, ArraySizeAdd(roots, 1UZ));
                const auto dimension = sectors->DMRGRootCapacity(
                    charge, ArraySizeAdd(cap, 1UZ), resource);
                native_roots = std::min(cap, dimension);
                complete_spectrum = dimension <= cap;
                ArrayRequire(native_roots >= ArrayMultiply(2UZ, roots) &&
                                 native_roots % 2 == 0,
                             ArrayErrorCode::kBounds);
              });
            }
          }
          const auto stride = reversal ? 2UZ : 1UZ;
          Buffer<double> values, weights;
          ci_context.Validate([&] {
            values = AllocateSolverBuffer<double>(resource, native_roots);
            weights = AllocateSolverBuffer<double>(resource, native_roots);
            std::ranges::fill(weights.Span(), 0.);
            const auto set_weights = [&](bool weighted) {
              for (auto i = first; i < n; ++i) {
                if (SameSector(first, i)) {
                  std::ranges::fill(
                      weights.Span().subspan(stride * levels[i].target.index,
                                             stride),
                      weighted ? levels[i].member_weight : 1.);
                }
              }
            };
            set_weights(true);
            if (std::ranges::none_of(weights.Span(),
                                     [](auto w) { return w > 0.; })) {
              set_weights(false);
            }
            if (reversal) {
              // Keep the Ritz neighbors needed to identify complete
              // clusters during truncation. Their physical weights
              // remain zero in the energy and density.
              auto least = std::numeric_limits<double>::infinity();
              for (auto value : weights.Span()) {
                if (value > 0.) {
                  least = std::min(least, value);
                }
              }
              std::ranges::replace(weights.Span(), 0., least);
            }
          });
          const DMRGSector binding{
              site_charges, charge, weights.Span(),
              as<int>(levels[first].target.twice_spin.value_or(0)),
              options.dmrg_davidson_threshold, row_swap_sign,
              // shortcut: measured for the compact, lowest-root 2C chart.
              RootTraits<n>::kSingleC1Spinor && run.physical_mps_homing &&
                      a >= 8 && stage == MCSCFActiveStage::kModel
                  ? std::min({1e-10, options.energy_tolerance,
                              options.dmrg_energy_accuracy})
                  : 0.};
          const auto mode =
              stage == MCSCFActiveStage::kInitial ? DMRGSolveMode::kInitial
              : stage == MCSCFActiveStage::kModel ? DMRGSolveMode::kModel
                                                  : DMRGSolveMode::kTrial;
          const auto observe = [&](const DMRGSweepReport* report) {
            if (options.dmrg_progress) {
              ci_context.Validate([&] {
                if (ci_context.Rank() == 0) {
                  options.dmrg_progress(stage, result.active_evaluations,
                                        run.slots[first], report);
                }
              });
            }
          };
          observe(nullptr);
          run.driver.dmrg_->SolveInto(input, values.Span(), binding, mode);
          const auto report = run.driver.dmrg_->SweepReport();
          observe(&report);
          const auto discarded = std::max(0., report.discarded_weight);
          valid = report.energy_change &&
                  *report.energy_change <= options.dmrg_energy_accuracy &&
                  std::isfinite(report.discarded_weight) &&
                  discarded <= options.dmrg_discarded_weight;
          std::array<double, n> parent_leakage{};
          if constexpr (CIQuaternionGroup<Group>) {
            if (row_swap_sign != 0) {
              for (auto i = first; i < n && valid; ++i) {
                if (SameSector(first, i)) {
                  const auto expectation = run.driver.dmrg_->RowSwapExpectation(
                      levels[i].target.index, resource, work.AvailableBytes());
                  parent_leakage[i] =
                      std::max(0., .5 * (1. - row_swap_sign * expectation));
                  valid = parent_leakage[i] <= 1e-8;
                }
              }
            }
          }
          std::array<std::size_t, n> spectral_size{};
          spectral_size.fill(1);
          std::array<double, n> root_energy{};
          for (auto i = first; i < n; ++i) {
            if (SameSector(first, i)) {
              root_energy[i] = values.Span()[stride * levels[i].target.index];
            }
          }
          if constexpr (kDouble && !CIQuaternionGroup<Group> &&
                        std::same_as<Antiunitary, RequireTimeReversal>) {
            if (valid && reversal) {
              const auto v = values.Span();
              valid = std::ranges::is_sorted(v);
              for (auto begin = 0UZ; begin < 2 * roots && valid;) {
                const auto end =
                    MCSCFClusterEnd(v, begin, options.dmrg_energy_accuracy);
                const auto size = end - begin;
                valid =
                    size % 2 == 0 && (end < native_roots || complete_spectrum);
                auto count = 0UZ;
                double weight = 0.;
                double sum = 0.;
                for (auto p = begin + 1; p < end; ++p) {
                  sum += v[p] - v[begin];
                }
                const auto mean = v[begin] + sum / as<double>(size);
                for (auto i = first; i < n; ++i) {
                  if (!SameSector(first, i)) {
                    continue;
                  }
                  const auto row = 2 * levels[i].target.index;
                  if (row >= begin && row < end) {
                    if (count == 0) {
                      weight = levels[i].member_weight;
                    }
                    valid &= weight == levels[i].member_weight;
                    ++count;
                    spectral_size[i] = size / 2;
                    root_energy[i] = mean;
                  }
                }
                if (valid && count != 0) {
                  valid = 2 * count == size;
                  // The time-reversal overlap matrix is skew-symmetric.
                  // Its squared norm equals Tr(P Theta P Theta^-1).
                  double norm = 0.;
                  const bool higher = size > 2;
                  for (auto p = begin; p < end && valid; ++p) {
                    for (auto q = begin; q < p + higher && valid; ++q) {
                      double ordinary = 0.;
                      const auto overlap = run.driver.dmrg_->KramersSiteOverlap(
                          p, q, *reversal, resource, work.AvailableBytes(),
                          higher ? &ordinary : nullptr);
                      if (higher) {
                        valid = std::abs(ordinary - (p == q ? 1. : 0.)) <=
                                1e-8 / as<double>(size);
                      }
                      if (p != q) {
                        norm += 2 * overlap * overlap;
                      }
                    }
                  }
                  valid &= MCSCFSubspaceFidelity(size, norm) >= 1. - 1e-8;
                }
                begin = end;
              }
            }
          }
          Buffer<double> physical;
          int density_ready = 0;
          const bool compact_model_density =
              RootTraits<n>::kSingleC1Spinor && run.physical_mps_homing &&
              a <= 8 && native_roots == 1 && stage == MCSCFActiveStage::kModel;
          if constexpr (RootTraits<n>::kPhysicalMPSHoming) {
            constexpr auto kMaxPhysicalRoots = 8UZ;
            if (run.physical_mps_homing && valid && cross.Size() &&
                native_roots <= kMaxPhysicalRoots &&
                !ci_context.MaxCount(rotation_bound <= .02)) {
              try {
                ci_context.Validate([&] {
                  physical = AllocateSolverBuffer<double>(
                      resource, ArrayMultiply(native_roots, native_roots));
                });
                const auto consume = [&](std::span<const T> trial) {
                  if (!compact_model_density || physical.Span()[0] <= .5) {
                    return;
                  }
                  try {
                    CIDeterminantOperator<T> op(input, resource,
                                                work.AvailableBytes());
                    const NDArray<const T, 1> root(trial, {trial.size()});
                    op.RDM1Into(root, root, one(4));
                    op.RDM2Into(root, root, two(5));
                    density_ready = 1;
                  } catch (const std::bad_alloc&) {
                    return;
                  } catch (const ArrayError& error) {
                    if (error.Code() != ArrayErrorCode::kWorkspace) {
                      throw;
                    }
                  }
                };
                if (!MCSCFTryMPSOverlapsInto(
                        *run.driver.dmrg_, a, electrons, closed_count, cross,
                        NDArray<double, 2>(physical.Span(),
                                           {native_roots, native_roots}),
                        work, ci_context, consume)) {
                  physical = {};
                } else if (compact_model_density) {
                  ci_context.Broadcast(std::span(&density_ready, 1), 0);
                }
              } catch (const ArrayError& error) {
                if (error.Code() != ArrayErrorCode::kWorkspace) {
                  throw;
                }
                physical = {};
                density_ready = 0;
              }
            }
          }
          const auto frame_error = physical.Size() ? 0. : rotation_bound;
          const auto overlap_squared = [&](std::size_t prior,
                                           std::size_t candidate) {
            if (physical.Size()) {
              return physical.Span()[prior * native_roots + candidate];
            }
            auto sum = 0.;
            for (auto p = 0UZ; p < stride; ++p) {
              for (auto q = 0UZ; q < stride; ++q) {
                const auto overlap = run.driver.dmrg_->TrialSiteOverlap(
                    stride * prior + p, stride * candidate + q);
                sum += overlap * overlap;
              }
            }
            return sum;
          };
          std::array<double, n> fidelity{};
          fidelity.fill(1.);
          auto subspace = spectral_size;
          if (valid && cross.Size()) {
            const auto groups = MCSCFDegenerateGroups<n>([&](auto i, auto j) {
              if (!SameSector(first, i) || !SameSector(first, j) ||
                  levels[i].member_weight != levels[j].member_weight) {
                return false;
              }
              const auto old_gap =
                  std::abs(result.roots[i].energy - result.roots[j].energy);
              const auto new_gap = std::abs(root_energy[i] - root_energy[j]);
              return std::min(old_gap, new_gap) <= options.dmrg_energy_accuracy;
            });
            for (auto i = first; i < n && valid; ++i) {
              if (!SameSector(first, i) || groups[i] != i) {
                continue;
              }
              std::size_t count = 0;
              double norm = 0.;
              for (auto j = i; j < n; ++j) {
                if (groups[j] != i) {
                  continue;
                }
                ++count;
                for (auto k = i; k < n; ++k) {
                  if (groups[k] == i) {
                    norm += overlap_squared(result.roots[j].sector_root,
                                            levels[k].target.index);
                  }
                }
              }
              const auto lower =
                  MCSCFSubspaceFidelity(count * stride, norm, frame_error);
              valid = lower > .5;
              // Singleton identities must still be separated from every
              // competitor, since those roots may carry different
              // weights.
              if (count == 1) {
                const auto root = levels[i].target.index;
                const auto prior = result.roots[i].sector_root;
                for (auto j = 0UZ; j < native_roots / stride && valid; ++j) {
                  if (j != root) {
                    valid = std::sqrt(lower) >
                            std::sqrt(overlap_squared(prior, j)) + frame_error;
                  }
                }
              }
              for (auto j = i; j < n; ++j) {
                if (groups[j] == i) {
                  fidelity[j] = lower;
                  subspace[j] = std::max(count, spectral_size[j]);
                }
              }
            }
          }
          const auto combine = [&](NDArray<const T, 2> d1,
                                   NDArray<const T, 4> d2, T weight) {
            CopyInto(d1, one(2), weight, T{1});
            CopyInto(d2, two(3), weight, T{1});
          };
          // Compact fits keep independent fallback densities to preserve
          // their validated macro trajectory.
          const bool trace_model_density =
              !kSpatial && stage == MCSCFActiveStage::kModel &&
              !compact_model_density && electrons > 1;
          const auto read_density = [&](std::size_t root) {
            const auto d1 = ci_context.Rank() == 0 ? one(4) : NDArray<T, 2>{};
            const auto d2 = ci_context.Rank() == 0 ? two(5) : NDArray<T, 4>{};
            if constexpr (kSpatial) {
              run.driver.dmrg_->SpinFreeRDMInto(root, root, d1, d2);
            } else if (!density_ready) {
              if (!trace_model_density) {
                run.driver.dmrg_->template RawRDMInto<1>(
                    root, root, d1.TransposeView({1, 0}));
              }
              run.driver.dmrg_->template RawRDMInto<2>(
                  root, root, d2.TransposeView({2, 3, 1, 0}));
            }
            ci_context.Validate([&] {
              if (ci_context.Rank() == 0) {
                if (trace_model_density && !density_ready) {
                  MCSCFOneRDMFromTwoInto(d2.AsConst(), electrons, d1);
                }
                const auto reconstructed = MCSCFWMKExpectation(
                    input.core_energy, input.one_body, input.chemists,
                    d1.AsConst(), d2.AsConst());
                ArrayRequire(
                    std::abs(reconstructed - values.Span()[root]) <=
                        std::max(10 * options.dmrg_energy_accuracy,
                                 1e-10 * std::max(1., std::abs(reconstructed))),
                    ArrayErrorCode::kNumeric);
              }
            });
            return std::pair{d1, d2};
          };
          const auto read_member = [&](std::size_t i,
                                       NDArray<T, 2> group_one = {},
                                       NDArray<T, 4> group_two = {},
                                       std::size_t count = 1) {
            const auto& level = levels[i];
            const auto root = stride * level.target.index;
            reports[i] = {level,
                          root_energy[i],
                          std::numeric_limits<double>::quiet_NaN(),
                          fidelity[i],
                          level.target.index,
                          report.energy_change,
                          discarded,
                          report.sweeps,
                          run.slots[first],
                          report.davidson_threshold,
                          report.bond_dimension,
                          charge,
                          subspace[i],
                          parent_leakage[i]};
            if (level.member_weight == 0.) {
              return;
            }
            if (spectral_size[i] > 1) {
              for (auto p = 0UZ; p < 2; ++p) {
                const auto [d1, d2] = read_density(root + p);
                ci_context.Validate([&] {
                  if (ci_context.Rank() == 0) {
                    combine(d1.AsConst(), d2.AsConst(), T(level.member_weight));
                    save_member(i, d1.AsConst(), T{.5}, T(p));
                  }
                });
              }
              return;
            }
            const auto [d1, d2] = read_density(root);
            ci_context.Validate([&] {
              if (ci_context.Rank() == 0) {
                if (count > 1) {
                  const T inv_count(1. / as<double>(count));
                  CopyInto(d1.AsConst(), group_one, inv_count, T{1});
                  CopyInto(d2.AsConst(), group_two, inv_count, T{1});
                  if constexpr (kDouble) {
                    if (algorithm == MCSCFAlgorithm::kSuperCI) {
                      sectors->CompleteDensity(level, d1, false);
                    }
                  }
                } else {
                  if constexpr (kDouble) {
                    sectors->CompleteDensity(level, d1);
                    sectors->CompleteDensity(level, d2);
                  }
                  combine(d1.AsConst(), d2.AsConst(),
                          T(level.member_weight * level.multiplicity));
                }
                save_member(i, d1.AsConst());
              }
            });
          };
          if constexpr (CIQuaternionGroup<Group> &&
                        std::same_as<Antiunitary, RequireTimeReversal>) {
            // The weighted density is invariant to unitary mixing
            // within an equal-weight group, even when trial energies
            // split enough to change the root-homing groups.
            const auto density_groups =
                MCSCFDegenerateGroups<n>([&](auto i, auto j) {
                  return SameSector(first, i) && SameSector(first, j) &&
                         levels[i].member_weight == levels[j].member_weight;
                });
            for (auto i = first; i < n && valid; ++i) {
              if (!SameSector(first, i) || density_groups[i] != i) {
                continue;
              }
              const auto count =
                  as<std::size_t>(std::ranges::count(density_groups, i));
              const auto& level = levels[i];
              Buffer<T> aggregate;
              NDArray<T, 2> group_one;
              NDArray<T, 4> group_two;
              const bool shared_density = count > 1 && level.member_weight > 0.;
              if (shared_density) {
                ci_context.Validate([&] {
                  if (ci_context.Rank() == 0) {
                    const auto d1 = one(4).Size(), d2 = two(5).Size();
                    aggregate =
                        AllocateSolverBuffer<T>(resource, ArraySizeAdd(d1, d2));
                    group_one = {aggregate.Span().first(d1), {a, a}};
                    group_two = {aggregate.Span().last(d2), {a, a, a, a}};
                    std::ranges::fill(aggregate.Span(), T{});
                  }
                });
              }
              for (auto j = i; j < n; ++j) {
                if (density_groups[j] == i) {
                  read_member(j, group_one, group_two, count);
                }
              }
              if (shared_density) {
                ci_context.Validate([&] {
                  if (ci_context.Rank() == 0) {
                    sectors->CompleteDensity(level, group_one);
                    sectors->CompleteDensity(level, group_two);
                    combine(
                        group_one.AsConst(), group_two.AsConst(),
                        T(count * level.member_weight * level.multiplicity));
                  }
                });
              }
            }
          } else {
            for (auto i = first; i < n && valid; ++i) {
              if (SameSector(first, i)) {
                read_member(i);
              }
            }
          }
        }
      } else
#endif
      {
        const auto solve_sectors = [&](ExecutionContext& sector_context,
                                       std::size_t lane) {
          for (auto first = 0UZ; first < n && valid; ++first) {
            bool visited = false;
            for (auto j = 0UZ; j < first; ++j) {
              visited |= SameSector(first, j);
            }
            if (visited || (groups > 1 && run.slots[first] % groups != lane)) {
              continue;
            }
            std::size_t roots = 0;
            for (auto j = first; j < n; ++j) {
              if (SameSector(first, j)) {
                roots = std::max(roots, levels[j].target.index + 1);
              }
            }
            const auto spin = levels[first].target.twice_spin.value_or(0);
            std::optional<MonomialAntiunitaryAction> same_irrep_reversal;
            if constexpr (kDouble && !CIQuaternionGroup<Group> &&
                          std::same_as<Antiunitary, RequireTimeReversal>) {
              const auto& level = levels[first];
              if (level.multiplicity == 2 &&
                  level.target.irrep == level.partner_irrep) {
                same_irrep_reversal.emplace(sectors->ActiveTimeReversal());
              }
            }
            const auto stride = same_irrep_reversal ? 2UZ : 1UZ;
            const CILocalBackend ci_budget{mol, work.AvailableBytes(),
                                           options.fixed_projector_electrons};
            auto* seed = use_ritz ? &ritz[first] : nullptr;
            double minimum_fidelity = .5;
            const auto use_states = [&](auto& op, auto vectors, auto values,
                                        auto quality,
                                        std::size_t tracking_bytes) {
              const auto& space = op.DistributedSpace();
              BudgetAllocator tracking(allocator, tracking_bytes);
              const auto degeneracy = std::max(1e-9, options.energy_tolerance);
              if (same_irrep_reversal && values.size() < op.Dimension()) {
                for (auto first_row = 0UZ; first_row < values.size();) {
                  const auto end =
                      MCSCFClusterEnd(values, first_row, degeneracy);
                  if (end == values.size()) {
                    // A sentinel beyond the cluster is required to prove
                    // closure.
                    values = values.first(first_row);
                    break;
                  }
                  first_row = end;
                }
              }
              if (values.size() / stride < roots) {
                valid = false;
                return;
              }
              const auto cluster = [&](std::size_t root) {
                const auto row = stride * root;
                if (!same_irrep_reversal) {
                  return std::pair{row, row + 1};
                }
                auto begin = 0UZ, end = 0UZ;
                do {
                  begin = end;
                  end = MCSCFClusterEnd(values, begin, degeneracy);
                } while (end <= row);
                return std::pair{begin, end};
              };
              const auto root_energy = [&](std::size_t root) {
                const auto [begin, end] = cluster(root);
                double shift = 0.;
                for (auto row = begin + 1; row < end; ++row) {
                  shift += values[row] - values[begin];
                }
                return origin +
                       (values[begin] + shift / as<double>(end - begin));
              };
              const auto root_residual = [&](std::size_t root) {
                const auto [begin, end] = cluster(root);
                double residual = 0.;
                for (auto row = begin; row < end; ++row) {
                  residual = std::hypot(residual, quality[row].residual);
                }
                return residual + (values[end - 1] - values[begin]);
              };
              const auto consume_roots = [&](const auto& find,
                                             const auto& select,
                                             const auto& read_state) {
                const auto groups =
                    MCSCFDegenerateGroups<n>([&](auto i, auto j) {
                      if (!cross.Size() || !SameSector(first, i) ||
                          !SameSector(first, j) ||
                          levels[i].member_weight != levels[j].member_weight) {
                        return false;
                      }
                      const auto old_gap = std::abs(result.roots[i].energy -
                                                    result.roots[j].energy);
                      const auto new_gap =
                          std::abs(root_energy(levels[i].target.index) -
                                   root_energy(levels[j].target.index));
                      return std::min(old_gap, new_gap) <=
                             std::max(1e-9, options.energy_tolerance);
                    });
                std::array<MCSCFHomedRoot, n> choices{};
                std::array<std::size_t, n> sizes{}, members{}, chosen{};
                for (auto i = first; i < n && valid; ++i) {
                  if (!SameSector(first, i) || groups[i] != i) {
                    continue;
                  }
                  auto count = 0UZ;
                  for (auto j = i; j < n; ++j) {
                    if (groups[j] == i) {
                      members[count++] = j;
                    }
                  }
                  if (count == 1) {
                    choices[i] = find(levels[i].target.index,
                                      result.coefficients[i].Span(),
                                      coefficients[i].Span());
                    sizes[i] = 1;
                    valid = choices[i].fidelity > minimum_fidelity;
                    continue;
                  }
                  const auto fidelity = select(
                      std::span(members).first(count),
                      [&](auto j) { return result.coefficients[j].Span(); },
                      [&](auto j) { return coefficients[j].Span(); },
                      std::span(chosen).first(count));
                  valid = fidelity > .5;
                  for (auto k = 0UZ; k < count; ++k) {
                    choices[members[k]] = {chosen[k], fidelity};
                    sizes[members[k]] = count;
                  }
                }
                for (auto i = first; i < n && valid; ++i) {
                  if (!SameSector(i, first)) {
                    continue;
                  }
                  const auto choice = choices[i];
                  const auto root = choice.index;
                  valid = choice.fidelity > .5;
                  for (auto j = first; j < i; ++j) {
                    valid &=
                        !SameSector(i, j) || reports[j].sector_root != root;
                  }
                  const auto [begin, end] = cluster(root);
                  if (same_irrep_reversal && end - begin > 2) {
                    auto selected = 0UZ;
                    for (auto j = first; j < n; ++j) {
                      const auto selected_row = 2 * choices[j].index;
                      if (SameSector(i, j) && selected_row >= begin &&
                          selected_row < end) {
                        valid &=
                            levels[j].member_weight == levels[i].member_weight;
                        ++selected;
                      }
                    }
                    valid &= 2 * selected == end - begin;
                  }
                  if (!valid) {
                    break;
                  }
                  reports[i] = {levels[i], root_energy(root),
                                root_residual(root), choice.fidelity, root};
                  reports[i].subspace_size =
                      std::max(sizes[i], (end - begin) / stride);
                  if (levels[i].member_weight == 0.) {
                    continue;
                  }
                  const bool receiving = sector_context.Rank() == 0;
                  const auto d1 = receiving ? one(4) : NDArray<T, 2>{};
                  const auto d2 = receiving ? two(5) : NDArray<T, 4>{};
                  if constexpr (kSpatial &&
                                (kFixedSz ||
                                 backend == MCSCFActiveBackend::kSTP)) {
                    // Homing already expanded the chosen state into
                    // alpha/beta order.
                    const auto alpha = (electrons + spin) / 2;
                    const NDArray<const double, 1> state(coefficients[i].Span(),
                                                         {dimensions[i]});
                    CISpinFreeCanonicalRDMsFromDeterminantsInto<double>(
                        a, alpha, electrons - alpha, state, state,
                        tracking.GetAllocator(), &sector_context, 0, {d1, d2},
                        2);
                  } else {
                    const auto state = read_state(root);
                    if constexpr (kSpatial) {
                      op.SpinFreeRDMInto(state, state, d1, d2);
                    } else {
                      op.RDM1Into(state, state, d1);
                      op.RDM2Into(state, state, d2);
                    }
                  }
                  sector_context.Validate([&] {
                    if (receiving) {
                      if constexpr (kDouble) {
                        sectors->CompleteDensity(levels[i], one(4));
                        sectors->CompleteDensity(levels[i], two(5));
                      }
                      save_member(i, one(4).AsConst());
                      const T weight(levels[i].member_weight *
                                     levels[i].multiplicity);
                      CopyInto(one(4).AsConst(), one(2), weight, T{1});
                      CopyInto(two(5).AsConst(), two(3), weight, T{1});
                    }
                  });
                }
              };
              if constexpr (kSpatial) {
                const auto alpha = (electrons + spin) / 2;
                WithMCSCFSpatialHoming(
                    op, vectors, values.size(), a, closed_count, alpha,
                    electrons - alpha, cross, tracking.GetAllocator(),
                    tracking_bytes, sector_context,
                    [&](auto find, auto select) {
                      consume_roots(find, select, [&](std::size_t root) {
                        return space.Column(vectors, root);
                      });
                    },
                    cache_expansion ? &expansion : nullptr);
              } else {
                const auto certified = WithMCSCFSpinorHoming(
                    op, vectors, values.size(), a, closed_count, electrons,
                    cross, allocator, tracking_bytes, sector_context,
                    consume_roots,
                    same_irrep_reversal ? &*same_irrep_reversal : nullptr,
                    values, degeneracy);
                valid &= certified;
              }
              if (valid && seed) {
                space.WithLocal(vectors, [&](auto local) {
                  seed->Stage(local, space.LocalBegin(), resource,
                              tracking_bytes, sector_context);
                });
              }
            };
            const auto guard =
                (cross.Size() ? 2UZ : 0UZ) + (same_irrep_reversal ? 1UZ : 0UZ);
            if constexpr (kDouble) {
              valid &= sectors->template WithRoots<kDirect>(
                  levels[first].target.irrep, ArrayMultiply(roots, stride),
                  ArrayMultiply(guard, stride), ci_budget, sector_context,
                  use_states, &ci_search[first], seed);
            } else {
              const auto solve = [&](std::size_t guards) {
                if constexpr (kSpatial) {
                  const auto frozen =
                      labels.Size() -
                      (kFixedSz && Group::kOrder > 1 ? 2 * a : a);
                  const CISTPSectorSelection symmetry{
                      labels.Span().subspan(frozen), levels[first].target.irrep,
                      labels.Span().first(frozen)};
                  const auto selection = [&] {
                    if constexpr (kFixedSz) {
                      return CISpatialSectorSelection{(electrons + spin) / 2,
                                                      symmetry};
                    } else {
                      return CISpinCSFSelection{spin, symmetry};
                    }
                  }();
                  return WithMCSCFSpatialSTP<Group, kDirect, backend,
                                             SpatialSpin>(
                      input, selection, roots, ci_budget, sector_context,
                      use_states, guards, &ci_search[first], seed);
                } else {
                  return WithMCSCFSpinorSTP<kDirect, backend>(
                      input, roots, ci_budget, sector_context, use_states,
                      guards, &ci_search[first], seed, run.dense_sa);
                }
              };
              if constexpr (n == 1 && !kDirect) {
                const bool single_model =
                    kSpatial
                        ? ((run.ground && levels[0].target.twice_spin == 0 &&
                            a >= 6 && a <= 8 && electrons == a) ||
                           (Group::kOrder > 1 && r >= 48 && r <= 64 && a >= 8))
                        : run.spinor_fit;
                const bool spinor_trial =
                    backend == MCSCFActiveBackend::kCASSCF && run.even_spinor &&
                    dimensions[0] > kMCSCFDenseSpinorLimit;
                if (guard == 2 && roots == 1 &&
                    (run.scalar_fit || spinor_trial ||
                     (stage == MCSCFActiveStage::kModel && single_model))) {
                  // Squared overlaps with orthonormal roots sum to at
                  // most one. Leave a margin above half for roundoff.
                  const auto prior_search = ci_search[first];
                  minimum_fidelity = .55;
                  if (solve(0) && valid) {
                    continue;
                  }
                  ci_search[first] = prior_search;
                  minimum_fidelity = .5;
                  valid = true;
                }
              }
              valid &= solve(guard);
            }
          }
        };
        if (groups == 1 &&
            (!run.compact_sector_owners || ci_context.Size() == 1)) {
          solve_sectors(ci_context, 0);
        } else if constexpr (n > 1 || RootTraits<n>::kSingleC1Exact) {
          std::ranges::fill(member_storage, T{});
          const auto rank = as<std::size_t>(ci_context.Rank());
          const auto lane = rank % groups;
          const auto prior_search = ci_search;
          const auto solve_group = [&](bool local) {
            std::exception_ptr failure;
            const auto solve_child = [&](ExecutionContext child) {
              try {
                solve_sectors(child, lane);
              } catch (...) {
                failure = std::current_exception();
              }
              child.Close();
            };
            if (!local) {
              solve_child(ci_context.Split(as<int>(lane), ci_context.Rank()));
            } else if (rank < groups) {
              solve_child(ci_context.Local(ci_context.Policy()));
            }
            try {
              ci_context.Validate([&] {
                if (failure) {
                  std::rethrow_exception(failure);
                }
              });
            } catch (...) {
              ci_search = prior_search;
              throw;
            }
          };
          try {
            solve_group(run.compact_sector_owners);
          } catch (const ArrayError& error) {
            if (!run.compact_sector_owners ||
                error.Code() != ArrayErrorCode::kWorkspace) {
              throw;
            }
            // Ritz rows acquired on a single owner cannot seed its team.
            run.compact_sector_owners = false;
            ritz = {};
            valid = true;
            FillInto(one(2), T{});
            FillInto(two(3), T{});
            std::ranges::fill(member_storage, T{});
            solve_group(false);
          }
          if (ci_context.MaxCount(!valid)) {
            ci_search = prior_search;
            return false;
          }
          // Only the sector leaders contribute weighted densities.
          if (groups > 1) {
            ci_context.Sum(one(2).Storage());
            ci_context.Sum(two(3).Storage());
          }
          if (!member_storage.empty()) {
            ci_context.ReduceSum(
                std::span<const T>(member_storage),
                ci_context.Rank() == 0 ? member_storage : std::span<T>{}, 0);
          }
          for (auto i = 0UZ; i < n; ++i) {
            // The first parent rank in each lane has its lane index.
            const auto owner = as<int>(run.slots[i] % groups);
            std::array<double, 3> quality{};
            std::array<std::size_t, 3> indices{};
            if (ci_context.Rank() == owner) {
              const auto& root = reports[i];
              quality = {root.energy, root.residual, root.fidelity};
              indices = {root.sector_root, root.subspace_size,
                         as<std::size_t>(ci_search[i])};
            }
            ci_context.Broadcast(std::span(quality), owner);
            ci_context.Broadcast(std::span(indices), owner);
            ci_context.Broadcast(coefficients[i].Span(), owner);
            reports[i] = {levels[i], quality[0], quality[1], quality[2],
                          indices[0]};
            reports[i].subspace_size = indices[1];
            ci_search[i] = as<MCSCFCISearch>(indices[2]);
          }
        }
      }
      if (!valid) {
        return false;
      }
      int consistent =
          ci_context.Rank() != 0 ||
          MCSCFConsistentRDM(one(2).AsConst(), two(3).AsConst(), electrons);
      ci_context.Broadcast(std::span(&consistent, 1), 0);
      if (consistent && groups == 1) {
        ci_context.Broadcast(one(2).Storage(), 0);
        ci_context.Broadcast(two(3).Storage(), 0);
      }
      return consistent != 0;
    }

    static double Energy(const auto& roots) {
      double total = 0.;
      for (const auto& root : roots) {
        total +=
            root.level.member_weight * root.level.multiplicity * root.energy;
      }
      return total;
    }

    NDArray<T, 2> RestartOne() {
      return NDArray<T, 2>(macro->restart.Bind(restart_density.Span(), 0),
                           {a, a});
    }

    NDArray<T, 4> RestartTwo() {
      return NDArray<T, 4>(macro->restart.Bind(restart_density.Span(), 1),
                           {a, a, a, a});
    }

    template <bool wmk>
    void WithMixed(const CITrialOrbitals<T>* trial, std::size_t retained,
                   bool occupied_only, auto&& consume) {
      bool published = false;
      const auto execute = [&] {
        const auto publish = [&](auto&&... args) {
          published = true;
          consume(std::forward<decltype(args)>(args)...);
        };
        const auto scope = !wmk && additive ? MCSCFMixedScope::kAdditive
                                            : MCSCFMixedScope::kComplete;
        if constexpr (kSpatial) {
          WithMCSCFSpatialMixedFrame<wmk>(
              reference, trial, occupied, options.integrals, run.coulomb,
              context, publish, MethodLimit() - retained, occupied_only,
              resident_coulomb.Span(), scope);
        } else {
          WithMCSCFSpinorMixedFrame<wmk>(
              run.driver.hf_, reference, trial, occupied, options.integrals,
              context, publish, MethodLimit() - retained,
              resident_coulomb.Span(), occupied_only, scope,
              !wmk && algorithm == MCSCFAlgorithm::kWMK && o >= 12
                  ? closed_count
                  : 0UZ);
        }
      };
      try {
        execute();
      } catch (const ArrayError& error) {
        if (published ||
            (!resident_coulomb.Size() && !origin_density.Size() &&
             !expansion.terms.Size()) ||
            error.Code() != ArrayErrorCode::kWorkspace) {
          throw;
        }
        resident_coulomb = {};
        origin_density = {};
        expansion = {};
        execute();
      }
    }

    bool Evaluate(const CITrialOrbitals<T>* trial, NDArray<const T, 2> cross,
                  std::array<MCSCFRootReport, n>& reports, auto& coefficients,
                  std::span<T> gradient, std::span<T> update,
                  double minimum_reduction, bool initial_evaluation = false) {
      bool valid = true;
      const auto live_frame = result.frame ? result.frame->Bytes() : 0;
      context.Require(live_frame <= work.AvailableBytes(),
                      ArrayErrorCode::kWorkspace);
      // The accepted frame remains live while a rival frame is evaluated.
      const auto retained =
          (result.frame && trial == &*result.frame) ? 0 : live_frame;
      const auto consume_mixed = [&](auto version, auto h, auto g) {
        const auto mixed =
            ArrayMultiply(ArraySizeAdd(h.Size(), g.Size()), sizeof(T));
        const auto trial_bytes = trial ? trial->Bytes() : 0;
        const auto frames = (trial && result.frame && trial != &*result.frame)
                                ? ArraySizeAdd(live_frame, trial_bytes)
                                : std::max(live_frame, trial_bytes);
        auto admission = work.ReserveBytes(ArraySizeAdd(mixed, frames));
        context.Require(bool(admission), ArrayErrorCode::kWorkspace);
        const auto& layout = macro->densities;
        const auto& one_layout = macro->members;
        Buffer<T> storage, member_one;
        context.Validate([&] {
          ArrayRequire(macro->peak - macro->bytes <= work.AvailableBytes(),
                       ArrayErrorCode::kWorkspace);
          storage = AllocateSolverBuffer<T>(resource, layout.elements);
          if (one_layout.elements) {
            member_one = AllocateSolverBuffer<T>(resource, one_layout.elements);
          }
        });
        const auto one = [&](auto i) {
          return NDArray<T, 2>(layout.Bind(storage.Span(), i), {a, a});
        };
        const auto two = [&](auto i) {
          return NDArray<T, 4>(layout.Bind(storage.Span(), i), {a, a, a, a});
        };
        double core = 0.;
        context.Validate([&] {
          core = MCSCFNormalOrderInto<kSpatial>(
              h, g, occupied,
              additive && context.Rank() != 0 ? 0. : run.classical, one(0),
              two(1));
        });
        if (additive) {
          context.Sum(std::span(&core, 1));
          context.Sum(one(0).Storage());
          context.Sum(two(1).Storage());
        }

        const auto save_member = [&](auto i, auto d1, T alpha = T{1},
                                     T beta = T{}) {
          if (algorithm == MCSCFAlgorithm::kSuperCI) {
            const NDArray<T, 2> dest(one_layout.Bind(member_one.Span(), i),
                                     {a, a});
            CopyInto(d1, dest, alpha, beta);
          }
        };
        const auto stage = trial && !initial_evaluation
                               ? MCSCFActiveStage::kTrial
                               : MCSCFActiveStage::kInitial;
        const auto solve = [&](ExecutionContext& active_context) {
          bool use = carry_ritz;
          return WithRitz(active_context, use, [&](bool seed) {
            return SolveActive(active_context, version, core, cross, reports,
                               coefficients, one, two, save_member,
                               member_one.Span(), stage, seed);
          });
        };
        const auto solve_physical = [&] {
          if constexpr (RootTraits<n>::kWideKRExact ||
                        RootTraits<n>::kCompactKR ||
                        (kSpatial && !kDMRG && n <= 4) ||
                        (kTwoComponent && !kDMRG && !kDouble &&
                         Group::kOrder == 1 && n == 1)) {
            if (CIGroups(context) == 1 &&
                (compact_spatial_physical_owner || wide_kr_owner ||
                 ((!kDouble || compact_kr_fit) &&
                  algorithm == MCSCFAlgorithm::kWMK &&
                  (cross_node || compact_kr_owner) &&
                  levels[0].target.index == 0 && (!kSpatial || r >= 32) &&
                  dimensions[0] <= (kSpatial ? 512 : 64)))) {
              // Each rank already has the current physical integrals.
              // Share the verified roots and densities after the solve.
              const auto prior_search = ci_search;
              std::array<std::size_t, 2 + 2 * n> summary{};
              std::exception_ptr failure;
              if (context.Rank() == 0) {
                try {
                  auto local = context.Local(context.Policy());
                  summary[1] = solve(local);
                  local.Close();
                } catch (...) {
                  failure = std::current_exception();
                }
                summary[0] = result.active_evaluations;
                for (auto i = 0UZ; i < n; ++i) {
                  summary[2 + 2 * i] = reports[i].sector_root;
                  summary[3 + 2 * i] = reports[i].subspace_size;
                }
              }
              context.Broadcast(std::span(summary), 0);
              result.active_evaluations = summary[0];
              try {
                context.Validate([&] {
                  if (failure) {
                    std::rethrow_exception(failure);
                  }
                });
              } catch (const ArrayError& error) {
                if (error.Code() != ArrayErrorCode::kWorkspace) {
                  throw;
                }
                ci_search = prior_search;
                ritz = {};
                return solve(context);
              }
              context.Broadcast(std::as_writable_bytes(std::span(ci_search)),
                                0);
              if (!summary[1]) {
                return false;
              }
              std::array<double, 3 * n> quality{};
              if (context.Rank() == 0) {
                for (auto i = 0UZ; i < n; ++i) {
                  quality[3 * i] = reports[i].energy;
                  quality[3 * i + 1] = reports[i].residual;
                  quality[3 * i + 2] = reports[i].fidelity;
                }
              }
              context.Broadcast(std::span(quality), 0);
              for (auto i = 0UZ; i < n; ++i) {
                reports[i] = {levels[i], quality[3 * i], quality[3 * i + 1],
                              quality[3 * i + 2], summary[2 + 2 * i]};
                reports[i].subspace_size = summary[3 + 2 * i];
                context.Broadcast(coefficients[i].Span(), 0);
              }
              context.Broadcast(one(2).Storage(), 0);
              context.Broadcast(two(3).Storage(), 0);
              if (algorithm == MCSCFAlgorithm::kSuperCIPT) {
                // The Dyall block also needs the projected Hamiltonian.
                context.Broadcast(one(0).Storage(), 0);
                context.Broadcast(two(1).Storage(), 0);
              }
              return true;
            }
          }
          return solve(context);
        };
        valid = solve_physical();
        if (!valid || !m) {
          return;
        }
        Buffer<T> fock_storage;
        std::span<T> effective, gf;
        context.Validate([&] {
          if (macro->fock) {
            fock_storage = AllocateSolverBuffer<T>(resource, macro->fock);
            effective = fock_storage.Span();
          } else {
            effective = mix_local.empty() ? two(5).Storage() : mix_local;
          }
          gf = effective.first(ArrayMultiply(r, o));
          MCSCFGeneralizedFockInto<kSpatial>(
              h, g, one(2).AsConst(), two(3).AsConst(),
              NDArray<T, 2>(gf, {r, o}), {}, false, &context);
        });
        if (additive) {
          context.Sum(gf);
        }
        context.Validate([&] {
          const NDArray<const T, 2> f(gf, {r, o});
          const auto projected = kDouble ? physical_gradient : gradient;
          for (auto k = 0UZ; k < singles.Size(); ++k) {
            const auto [to, from] = singles.Span()[k];
            const auto q = mapping[to];
            projected[k] = ArrayConjugate(f.At({to, mapping[from]})) -
                           (q == o ? T{} : f.At({from, q}));
          }
          if constexpr (kDouble) {
            MCSCFPullSinglesGradientInto(links.Span(), projected, gradient);
          }
        });
        const auto capture_restart = [&] {
          if (!restart_enabled ||
              result.energy - Energy(reports) < minimum_reduction) {
            return;
          }
          double maximum = 0.;
          for (auto value : gradient) {
            maximum = std::max(maximum, 2 * std::abs(value));
          }
          int capture =
              maximum > options.gradient_tolerance && maximum <= restart_window;
          if (context.Size() > 1) {
            context.Broadcast(std::span(&capture, 1), 0);
          }
          if (!capture) {
            return;
          }
          try {
            context.Validate([&] {
              restart_density =
                  AllocateSolverBuffer<T>(resource, macro->restart.elements);
              CopyInto(one(2).AsConst(), RestartOne());
              CopyInto(two(3).AsConst(), RestartTwo());
            });
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kWorkspace) {
              throw;
            }
            restart_density = {};
          }
        };
        if (!m || algorithm == MCSCFAlgorithm::kWMK) {
          capture_restart();
          // Keep the physical RDMs only until the next orbital trial.
          if (m && options.max_cycles && !restart_enabled &&
              (run.scalar_fit ||
               (run.even_spinor && backend == MCSCFActiveBackend::kCASSCF)) &&
              context.AgreePrepared([&] {
                return storage.Bytes() <= work.AvailableBytes() / 64;
              })) {
            density_frame = version;
            origin_density = std::move(storage);
          }
          return;
        }
        if (algorithm == MCSCFAlgorithm::kSuperCI) {
          context.Broadcast(member_one.Span(), 0);
        }
        const NDArray<T, 2> f(effective, {r, r});
        // The driver already reserved trial and reference bytes.
        MCSCFFockInto(
            run.driver.hf_, reference, trial, occupied.first(closed_count),
            occupied.subspan(closed_count), one(2).AsConst(), f, context,
            MethodLimit() + trial_bytes, partition,
            {reference.Frame(), options.integrals, resident_coulomb.Span()},
            wide_kr_stp && options.integrals == GtoBackend::kLibcint);
        context.Validate([&] {
          const auto& plan = macro->model;
          auto extra = AllocateSolverBuffer<T>(resource, plan.elements);
          const auto slot = [&](auto i, std::span<T> reuse) {
            return plan.counts[i] ? plan.Bind(extra.Span(), i) : reuse;
          };
          const std::array shape{singles.Size(), singles.Size()};
          const NDArray<T, 2> metric(slot(0, mix_temp), shape);
          const NDArray<T, 2> block(slot(1, mix_error), shape);
          const auto scratch = slot(2, two(5).Storage());
          const auto solve = [&]<bool perturbative>() {
            if constexpr (kDouble) {
              MCSCFReducedSuperCIStepInto<perturbative>(
                  metric.AsConst(), block.AsConst(), links.Span(),
                  Chart::kRealCoordinates, gradient, update, resource,
                  work.AvailableBytes(), radius);
            } else {
              MCSCFSuperCIStepInto<perturbative>(
                  metric.AsConst(), block.AsConst(),
                  NDArray<const T, 1>(gradient, {m}),
                  NDArray<T, 1>(update, {m}), resource, work.AvailableBytes(),
                  radius);
            }
          };
          if (algorithm == MCSCFAlgorithm::kSuperCI) {
            FillInto(one(4), T{});
            std::array<double, n> origins{};
            for (auto i = 0UZ; i < n; ++i) {
              if (!levels[i].member_weight) {
                continue;
              }
              const NDArray<const T, 2> rd(
                  one_layout.Bind(member_one.Span(), i), {a, a});
              for (auto p = 0UZ; p < a; ++p) {
                for (auto q = 0UZ; q < a; ++q) {
                  origins[i] += std::real(f.At({occupied[closed_count + p],
                                                occupied[closed_count + q]}) *
                                          rd.At({q, p}));
                }
              }
            }
            for (auto i = 0UZ; i < n; ++i) {
              const auto& level = levels[i];
              if (level.member_weight == 0.) {
                continue;
              }
              auto origin = origins[i];
              if constexpr (kDouble && !CIQuaternionGroup<Group> &&
                            std::same_as<Antiunitary, RequireTimeReversal>) {
                if (reports[i].subspace_size > 1 &&
                    level.target.irrep == level.partner_irrep &&
                    level.multiplicity == 2) {
                  // Use the equal-diagonal gauge of the projected Fock
                  // operator inside a completely selected Kramers
                  // cluster.
                  auto members = 1UZ;
                  for (auto j = 0UZ; j < n; ++j) {
                    if (j != i && SameSector(i, j) &&
                        reports[j].energy == reports[i].energy &&
                        levels[j].member_weight == level.member_weight) {
                      origin += origins[j];
                      ++members;
                    }
                  }
                  origin /= as<double>(members);
                }
              }
              const NDArray<const T, 2> rd(
                  one_layout.Bind(member_one.Span(), i), {a, a});
              CopyInto(rd, one(4),
                       T(origin * level.member_weight * level.multiplicity),
                       T{1});
            }
            MCSCFSuperCIBlocksInto<kSpatial>(
                f.AsConst(), one(2).AsConst(), two(3).AsConst(),
                occupied.subspan(closed_count), partition, singles.Span(),
                metric, block, scratch, one(4).AsConst());
            solve.template operator()<false>();
          } else {
            MCSCFSuperCIBlocksInto<kSpatial, true>(
                f.AsConst(), one(2).AsConst(), two(3).AsConst(),
                occupied.subspan(closed_count), partition, singles.Span(),
                metric, block, scratch, one(0).AsConst(), two(1).AsConst());
            solve.template operator()<true>();
          }
        });
        capture_restart();
      };
      WithMixed<false>(trial, retained, false, consume_mixed);
      return valid;
    }

    void UpdateNorms() {
      double norm = 0.;
      result.gradient_max = 0.;
      for (auto value : coupling) {
        const auto component = 2 * std::abs(value);
        norm += component * component;
        result.gradient_max = std::max(result.gradient_max, component);
      }
      result.gradient_rms = m ? std::sqrt(norm / m) : 0.;
    }

    double StationaryRoundoff() const {
      // The energy can reach roundoff before the largest orbital
      // gradient. Such trials still have to show physical gradient
      // progress.
      if (((kSpatial && !kDMRG && algorithm == MCSCFAlgorithm::kWMK) ||
           large_owner_fit || compact_kr_fit || compact_scalar_fit ||
           run.fitted_spinor_ground || run.fitted_sa) &&
          result.gradient_max > options.gradient_tolerance &&
          result.gradient_max <= 10 * options.gradient_tolerance) {
        return std::min(options.energy_tolerance,
                        128 * std::numeric_limits<double>::epsilon() *
                            std::abs(result.energy));
      }
      return 0.;
    }

    bool WMKStep(bool internal, bool fixed = false, bool allow_refit = true,
                 std::optional<std::size_t> step_limit = {}) {
      wmk_trial_origin = {};
      // Anchor the starting active space before fitting all rotations.
      const auto fit_limit = internal && run.spinor_fit && joint_spinor_fit &&
                                     result.iterations == 0
                                 ? 1UZ
                                 : step_limit.value_or(options.wmk_microsteps);
      const auto coordinates =
          internal ? wmk_indices.first(internal_count) : wmk_indices;
      const auto count = coordinates.size();
      if (coordinates.empty() ||
          (!internal && !fixed && count == internal_count)) {
        return false;
      }
      // shortcut: measured on wide single-root scalar direct FCI fits.
      const bool wide_direct_fit =
          kDirect && run.wide_scalar_wmk && !internal && !fixed &&
          count > kMCSCFWMKExtendedLimit && count <= 1024;
      MCSCFWMKReport report, total;
      const auto live = result.frame ? result.frame->Bytes() : 0;
      NDArray<const T, 2> rebase;
      double model_origin = result.energy, model_shift = 0.;
      bool origin_lost = false;
      Buffer<double> refit_diagonal;
      bool reuse_diagonal = false;
      const NDArray<T, 1> full_step(step, {m});
      const NDArray<T, 1> full_gradient(trial_direction, {m});
      const auto expand = [&](auto x) {
        FillInto(full_step, T{});
        for (auto i = 0UZ; i < count; ++i) {
          full_step.At({coordinates[i]}) = x.At({i});
        }
        return full_step.AsConst();
      };
      const auto project = [&](auto g) {
        for (auto i = 0UZ; i < count; ++i) {
          g.At({i}) = full_gradient.At({coordinates[i]});
        }
      };
      const auto fit_inner = [&](ExecutionContext& fit_context,
                                 AO2MODataVersion version,
                                 MCSCFWMKIntegrals<T> panels,
                                 std::size_t microsteps, double refit_shift) {
        const SCFCoordinateSpace<T, Chart> space(count);
        const auto dimension = space.Dimension();
        const auto electronic = panels.one.shape()[0];
        // Reuse complete Hessian images for moderately sized real
        // Kramers charts when the packed active update fits.
        const bool extended =
            kDouble && kSCFRealCoordinates<Chart> && !internal && !fixed &&
            reference.Frame().layout != AOFrameLayout::kRkb &&
            dimension > kMCSCFWMKCompleteLimit &&
            dimension <= kMCSCFWMKExtendedLimit && electronic >= 64 &&
            electronic <= Model::kExtendedActivePairLimit && a >= 8 &&
            microsteps >= 8;
        const bool occupied_response =
            !kSpatial && (RootTraits<n>::kSingleC1Spinor || run.fitted_sa) &&
            !kDMRG && internal && !fixed &&
            dimension >= 2 * kMCSCFWMKSubspace && !panels.cross.Size() &&
            electronic == o;
        const bool parallel_mixed = electronic >= 32 || occupied_response ||
                                    (run.scalar_fit && !internal);
        std::optional<Model> model;
        TensorMemoryPlan<T, 9> layout;
        for (auto i = 0; i < 4; ++i) {
          const auto extent = fixed && i ? 0UZ : a;
          layout.Add(std::array{extent, a});
          layout.Add(std::array{extent, a, a, a});
        }
        layout.Add(std::array{fixed ? 0UZ : o, o});
        Buffer<T> storage;
        // Leave the smallest permitted AH fit live alongside optional
        // response panels.
        std::size_t minimum = 0;
        const auto panel_room = [&] {
          const auto room = work.AvailableBytes();
          return room - std::min(room, minimum);
        };
        fit_context.Validate([&] {
          minimum =
              MCSCFWMKMicroPlan<SCFCoordinateSpace<T, Chart>>::Prepare(
                  space, microsteps, fixed, false, refit_diagonal.Size() != 0)
                  .Bytes();
          const auto required =
              Model::Workspace(chart, panels.occupied_index.size(), o,
                               electronic)
                  .Bytes();
          ArrayRequire(ArraySizeAdd(required, layout.Bytes()) <= panel_room(),
                       ArrayErrorCode::kWorkspace);
          model.emplace(
              chart, panels, occupied, resource,
              fixed || extended || parallel_mixed ? &fit_context : nullptr);
          storage = AllocateSolverBuffer<T>(resource, layout.elements);
        });
        const bool packed_pairs =
            !internal &&
            (electronic <= Model::kActivePairLimit || extended ||
             ((kTwoComponent ||
               reference.Frame().layout == AOFrameLayout::kRkb) &&
              (electronic <= Model::kExtendedActivePairLimit ||
               reference.Molecule().View().coulomb)) ||
             (kSpatial && ((electronic <= Model::kExtendedActivePairLimit &&
                            o <= Model::kActivePairLimit / 2) ||
                           reference.Molecule().View().coulomb))) &&
            fit_context.AgreePrepared([&] {
              return model->TryPrepareActivePairs(resource, panel_room());
            });
        if (!packed_pairs) {
          model->ReleaseActivePairs();
        }
        const bool compact_spinor_fock = kTwoComponent && !kDouble && !kDMRG &&
                                         packed_pairs && Group::kOrder == 1 &&
                                         n == 1;
        const bool active_fock = run.fitted_spinor_ground && a >= 8;
        if ((active_fock ||
             (!internal &&
              (panels.packed ||
               (a >= 8 && (electronic >= 64 || compact_spinor_fock))))) &&
            !fit_context.AgreePrepared([&] {
              return model->TryPrepareFockContraction(resource, panel_room(),
                                                      a);
            })) {
          model->ReleaseFockContraction();
        }
        if constexpr ((!kDMRG && RootTraits<n>::kSingleC1Spinor) ||
                      RootTraits<n>::kWideKRExact || RootTraits<n>::kSpinorSA) {
          if ((!RootTraits<n>::kSpinorSA || run.fitted_sa) &&
              (!internal || occupied_response) && !fixed &&
              (o >= 8 || reference.Molecule().View().coulomb ||
               (run.scalar_fit && packed_pairs)) &&
              (RootTraits<n>::kWideKRExact ? panels.packed != nullptr
                                           : levels[0].target.index == 0) &&
              !fit_context.AgreePrepared([&] {
                return model->TryPrepareMixedGemm(resource, panel_room());
              })) {
            model->ReleaseMixedGemm();
          }
        }
        const auto one = [&](auto i) {
          return NDArray<T, 2>(layout.Bind(storage.Span(), i), {a, a});
        };
        const auto two = [&](auto i) {
          return NDArray<T, 4>(layout.Bind(storage.Span(), i), {a, a, a, a});
        };
        const NDArray<T, 2> cross(layout.Bind(storage.Span(), 8),
                                  {fixed ? 0UZ : o, o});
        if constexpr (!kSpatial) {
          if (packed_pairs && !fixed && run.coulomb != 0.) {
            const auto cols = result.frame
                                  ? result.frame->Coefficients(reference)
                                  : reference.Coefficients();
            model->TryPrepareFittedActive(
                fit_context, mol.View(), {reference.Frame(), version, cols, {}},
                a, run.coulomb, resource, panel_room());
          }
        }
        const auto frozen_one = fixed ? RestartOne() : one(6);
        const auto frozen_two = fixed ? RestartTwo() : two(7);
        bool origin = true;
        bool seed_model = !kDMRG;
        const auto matches_origin = [&](double value) {
          return std::abs(value - result.energy) <=
                 1e-10 * std::max(1., std::abs(value));
        };
        const auto check_origin = [&](double value) {
          ArrayRequire(rebase.Size() || matches_origin(value),
                       ArrayErrorCode::kNumeric);
          model_origin = value;
          model->Freeze(frozen_one.AsConst(), frozen_two.AsConst());
          origin = false;
        };
        const auto model_evaluate =
            [&](auto x, auto g) -> std::optional<MCSCFWMKPoint> {
          double core = 0.;
          const auto full_x = expand(x);
          if (fixed) {
            double value = 0.;
            fit_context.Validate([&] {
              core = model->Active(full_x, run.classical, one(0), two(1));
              value = MCSCFWMKExpectation(
                  core, one(0).AsConst(), two(1).AsConst(),
                  frozen_one.AsConst(), frozen_two.AsConst());
              if (origin && !matches_origin(value)) {
                FillInto(g, T{});
                value = result.energy;
                return;
              }
              model->Gradient(full_x, frozen_one.AsConst(),
                              frozen_two.AsConst(), full_gradient);
              project(g);
              if (origin) {
                check_origin(value);
              }
            });
            return MCSCFWMKPoint{value, 0.};
          }
          // The dense RKB work scales with both occupied and electronic
          // rows.
          const bool split = !origin && !internal &&
                             (panels.packed || panels.same.Size() >= 65'536) &&
                             model->CanSplitActive();
          fit_context.Validate([&] {
            core = internal ? model->ActiveExactOccupied(full_x, run.classical,
                                                         one(0), two(1))
                            : model->Active(full_x, run.classical, one(0),
                                            two(1), split);
            const auto u = model->Unitary();
            for (auto p = 0UZ; p < o; ++p) {
              for (auto q = 0UZ; q < o; ++q) {
                if constexpr (kSpatial && !kDMRG) {
                  if (rebase.Size()) {
                    T value{};
                    for (auto k : occupied) {
                      value +=
                          rebase.At({occupied[p], k}) * u.At({k, occupied[q]});
                    }
                    cross.At({p, q}) = value;
                    continue;
                  }
                }
                cross.At({p, q}) = u.At({occupied[p], occupied[q]});
              }
            }
          });
          if (split) {
            fit_context.Sum(std::span(&core, 1));
            fit_context.Sum(one(0).Storage());
            fit_context.Sum(two(1).Storage());
          }
          std::array<MCSCFRootReport, n> roots{};
          // Only the unshifted model at the accepted frame has already
          // been solved. Recheck its energy against the new panels.
          const bool known =
              origin && !rebase.Size() && origin_density.Size() &&
              fit_context.AgreePrepared([&] {
                if (version != density_frame) {
                  return false;
                }
                const auto& saved = macro->densities;
                CopyInto(NDArray<const T, 2>(
                             saved.Bind(origin_density.Span(), 2), {a, a}),
                         one(2));
                CopyInto(
                    NDArray<const T, 4>(saved.Bind(origin_density.Span(), 3),
                                        {a, a, a, a}),
                    two(3));
                return matches_origin(MCSCFWMKExpectation(
                    core, one(0).AsConst(), two(1).AsConst(), one(2).AsConst(),
                    two(3).AsConst()));
              });
          if (known) {
            roots = result.roots;
          }
          ++version.revision;
          const auto solved =
              known || WithRitz(fit_context, seed_model, [&](bool seed) {
                return SolveActive(
                    fit_context, version, core, cross.AsConst(), roots,
                    run.trial_coefficients, one, two, [](auto...) {}, {},
                    MCSCFActiveStage::kModel, seed);
              });
          if (!solved) {
            origin_lost = origin && rebase.Size();
            return std::nullopt;
          }
          double residual = 0.;
          for (const auto& root : roots) {
            if constexpr (kDMRG) {
              residual = std::max(residual,
                                  std::max(*root.sweep_energy_change,
                                           std::sqrt(root.discarded_weight)));
            } else {
              residual = std::max(residual, root.residual);
            }
          }
          fit_context.Validate([&] {
            model->Gradient(full_x, one(2).AsConst(), two(3).AsConst(),
                            full_gradient, internal);
            project(g);
            if (origin) {
              CopyInto(one(2).AsConst(), frozen_one);
              CopyInto(two(3).AsConst(), frozen_two);
              check_origin(Energy(roots));
            }
          });
          if (split) {
            fit_context.Sum(g.Storage());
          }
          return MCSCFWMKPoint{Energy(roots), residual};
        };
        const bool analytic_diagonal =
            (run.scalar_fit && !fixed) || dimension > kMCSCFWMKCompleteLimit;
        const auto hessian = [&](auto q, auto bq) {
          // Only a matrix-free chart with an analytic diagonal calls
          // the action on the same directions in every rank.
          const bool collective = (std::same_as<Chart, SCFOrbitalChart> ||
                                   kSCFRealCoordinates<Chart>) &&
                                  !(extended && packed_pairs) &&
                                  analytic_diagonal;
          model->Hessian(expand(q), frozen_one.AsConst(), frozen_two.AsConst(),
                         full_gradient, collective ? &fit_context : nullptr);
          project(bq);
        };
        const auto proposed = fixed ? restart_direction : direction;
        const NDArray<T, 1> packed(proposed.first(count), {count});
        const auto finish = [&](bool accept) {
          if (!fixed) {
            FinishActive(accept);
          }
        };
        const auto refresh = [&](auto x, double displacement) {
          bool refresh_base = false;
          if constexpr (kSpatial && !kDMRG) {
            // shortcut: bounded scalar fits with measured benefit, until
            // the refresh is characterized for larger charts.
            refresh_base = !internal && !fixed && microsteps >= 12 &&
                           electronic <= Model::kActivePairLimit &&
                           dimension > kMCSCFWMKCompleteLimit &&
                           dimension <= kMCSCFWMKExtendedLimit &&
                           fit_context.MaxCount(displacement >= .25 * radius);
          } else if constexpr (RootTraits<n>::kCompactKR) {
            // shortcut: measured on small odd C1* lowest doublets.
            refresh_base = compact_kr_fit && !internal && !fixed &&
                           levels[0].target.index == 0 &&
                           levels[0].multiplicity == 2 &&
                           result.coefficients[0].Size() <= 64 &&
                           fit_context.MaxCount(displacement >= .15 * radius);
          }
          if (refresh_base) {
            fit_context.Validate([&] {
              CopyInto(one(2).AsConst(), frozen_one);
              CopyInto(two(3).AsConst(), frozen_two);
              model->Freeze(frozen_one.AsConst(), frozen_two.AsConst(),
                            expand(x));
            });
          }
          return refresh_base;
        };
        const auto diagonal = [&](std::span<double> values) {
          if constexpr (std::same_as<Chart, SCFOrbitalChart> ||
                        kSCFRealCoordinates<Chart>) {
            if (analytic_diagonal) {
              const auto ranks = as<std::size_t>(fit_context.Size()),
                         rank = as<std::size_t>(fit_context.Rank());
              const auto fill = [&] {
                if (ranks > 1) {
                  std::ranges::fill(values, 0.);
                }
                fit_context.ForEach(
                    values.size() / ranks + (rank < values.size() % ranks),
                    [&](std::size_t k, WorkerContext) {
                      const auto j = rank + k * ranks;
                      T unit{1.};
                      if constexpr (!std::same_as<T, double>) {
                        if (j >= count) {
                          unit = T{0., 1.};
                        }
                      }
                      values[j] = model->OriginHessianDiagonal(
                          coordinates[j % count], unit, frozen_one.AsConst(),
                          frozen_two.AsConst());
                    });
              };
              if (ranks > 1) {
                fit_context.Sum(values, fill);
              } else {
                fill();
              }
              return true;
            }
          }
          return false;
        };
        auto model_noise = fixed ? 0. : StationaryRoundoff();
        if (wide_direct_fit &&
            result.gradient_max <= 256 * options.gradient_tolerance) {
          // The model still requires gradient decrease within roundoff.
          model_noise =
              std::max(model_noise,
                       std::min(options.energy_tolerance,
                                32 * std::numeric_limits<double>::epsilon() *
                                    std::abs(result.energy)));
        }
        // Keep enough real AH directions for both quadratures of the
        // degenerate spinors. A truncated fit still checks the physical
        // step.
        auto subspace = (run.spinor_fit || run.dense_sa) && !fixed
                            ? 2 * kMCSCFWMKSubspace
                            : kMCSCFWMKSubspace;
        const auto optimize = [&](bool complete) {
          return MCSCFWMKMicroInto<kSCFRealCoordinates<Chart>>(
              space, model_evaluate, hessian, finish, packed,
              fixed ? std::min(radius, .01) : radius,
              .2 * options.gradient_tolerance, microsteps, resource,
              work.AvailableBytes(), fit_context, fixed, complete, refit_shift,
              refresh, refit_diagonal.Span(), reuse_diagonal, model_noise,
              diagonal,
              kTwoComponent && !kDouble && !kDMRG ? EighDriver::kDivideConquer
                                                  : EighDriver::kQr,
              wide_direct_fit, joint_spinor_fit && !internal && !fixed,
              subspace, noise_progress, run.dense_sa);
        };
        bool complete =
            !fixed && !run.scalar_fit && dimension > kMCSCFWMKSubspace &&
            (dimension <= kMCSCFWMKCompleteLimit || (extended && packed_pairs));
        for (;;) {
          try {
            report = optimize(complete);
            break;
          } catch (const ArrayError& error) {
            if (error.Code() != ArrayErrorCode::kWorkspace) {
              throw;
            }
            if (!complete && subspace > kMCSCFWMKSubspace) {
              subspace = kMCSCFWMKSubspace;
            } else if (!model->ReleaseMixedGemm()) {
              if (model->ReleaseActivePairs()) {
                if (extended) {
                  complete = false;
                }
              } else if (!model->ReleaseFockContraction()) {
                if (!complete) {
                  throw;
                }
                complete = false;
              }
            }
            // Retry at the same accepted frame after freeing scratch.
            FinishActive(false, true);
            ritz = {};
            origin = true;
          }
        }
        if (!carry_ritz) {
          ritz = {};
        }
        if (std::isfinite(refit_shift)) {
          model_shift = space.Norm(packed);
        }
        CopyInto(expand(packed.AsConst()), NDArray<T, 1>(proposed, {m}));
        total.microsteps += report.microsteps;
        total.solves += report.solves;
        total.updates += report.updates;
        total.actions += report.actions;
        total.reduction = report.reduction;
        if (rebase.Size()) {
          total.reduction += result.energy - model_origin;
        }
      };
      const auto fit = [&](AO2MODataVersion version,
                           MCSCFWMKIntegrals<T> panels, std::size_t microsteps,
                           double refit_shift =
                               std::numeric_limits<double>::infinity()) {
        if constexpr (!kDMRG &&
                      (RootTraits<n>::kWideKRExact ||
                       RootTraits<n>::kCompactKR || (kSpatial && n <= 4) ||
                       (!kDouble && Group::kOrder == 1 && n == 1))) {
          const auto owner_fit = [&] {
            if constexpr (RootTraits<n>::kWideKRExact) {
              if (wide_kr_owner && !internal && !fixed) {
                return true;
              }
            }
            if constexpr (kSpatial) {
              return (count <= kMCSCFWMKCompleteLimit ||
                      (large_owner_fit && !internal && !fixed &&
                       result.gradient_max > (wide_direct_fit ? 10 : 100) *
                                                 options.gradient_tolerance)) &&
                     compact_spatial_ci;
            } else {
              // The full internal Hessian has independent columns.
              if (internal && (panels.packed || !kSCFRealCoordinates<Chart>) &&
                  count >= kMCSCFWMKSubspace) {
                return false;
              }
              return (!kDouble || compact_kr_owner) && !fixed &&
                     count <= kMCSCFWMKCompleteLimit / 2 &&
                     levels[0].target.index == 0 && dimensions[0] <= 64 &&
                     reference.Frame().layout != AOFrameLayout::kRkb;
            }
          };
          const bool compact_spatial_owner = kSpatial && n == 1 &&
                                             Group::kOrder > 1 &&
                                             levels[0].target.index == 0;
          if (context.Size() > 1 &&
              (!kSpatial || cross_node || large_owner_fit ||
               compact_spatial_owner) &&
              owner_fit()) {
            // Mixed panels and accepted CI vectors are already
            // replicated. Publish the proposal only after every rank
            // agrees on status.
            const auto prior_search = ci_search;
            const auto prior_model_origin = model_origin;
            const auto prior_origin_lost = origin_lost;
            std::exception_ptr failure;
            if (context.Rank() == 0) {
              try {
                auto local = context.Local(context.Policy());
                fit_inner(local, version, panels, microsteps, refit_shift);
                local.Close();
              } catch (...) {
                failure = std::current_exception();
              }
            }
            std::array<std::size_t, 7> counts{
                report.microsteps, total.microsteps, total.solves,
                total.updates,     total.actions,    result.active_evaluations,
                origin_lost};
            context.Broadcast(std::span(counts), 0);
            result.active_evaluations = counts[5];
            origin_lost = counts[6] != 0;
            try {
              context.Validate([&] {
                if (failure) {
                  std::rethrow_exception(failure);
                }
              });
            } catch (const ArrayError& error) {
              if (error.Code() != ArrayErrorCode::kWorkspace) {
                throw;
              }
              ci_search = prior_search;
              model_origin = prior_model_origin;
              origin_lost = prior_origin_lost;
              ritz = {};
              fit_inner(context, version, panels, microsteps, refit_shift);
              return;
            }
            report.microsteps = counts[0];
            if (refit_diagonal.Size() && !reuse_diagonal && report.microsteps) {
              context.Broadcast(refit_diagonal.Span(), 0);
            }
            total.microsteps = counts[1];
            total.solves = counts[2];
            total.updates = counts[3];
            total.actions = counts[4];
            context.Broadcast(std::as_writable_bytes(std::span(ci_search)), 0);
            std::array<double, 3> scalars{model_shift, model_origin,
                                          total.reduction};
            context.Broadcast(std::span(scalars), 0);
            model_shift = scalars[0];
            model_origin = scalars[1];
            total.reduction = scalars[2];
            context.Broadcast(fixed ? restart_direction : direction, 0);
            return;
          }
        }
        fit_inner(context, version, panels, microsteps, refit_shift);
      };
      const auto build = [&](AO2MODataVersion version,
                             MCSCFWMKIntegrals<T> panels) {
        auto admission = work.ReserveBytes(ArraySizeAdd(live, panels.Bytes()));
        context.Require(bool(admission), ArrayErrorCode::kWorkspace);
        if constexpr (kSpatial && !kDMRG) {
          // shortcut: compact panels and long fits only, until larger
          // active-space cases justify the cost of repeated refits.
          // A compact single-root fit is cheaper to verify directly.
          if (allow_refit && !joint_scalar_fit && !internal && !fixed &&
              internal_count && fit_limit >= 12 &&
              (panels.one.shape()[0] <= Model::kActivePairLimit ||
               UseSpatialPairs(panels.one.shape()[0])) &&
              context.MaxCount(result.gradient_max > 1e-4)) {
            const bool select_refit = Group::kOrder == 1 && n == 1 &&
                                      levels[0].target.index == 0 &&
                                      count > kMCSCFWMKExtendedLimit;
            if (select_refit) {
              try {
                context.Validate([&] {
                  refit_diagonal =
                      AllocateSolverBuffer<double>(resource, count);
                });
              } catch (const ArrayError& error) {
                if (error.Code() != ArrayErrorCode::kWorkspace) {
                  throw;
                }
                refit_diagonal = {};
              }
            }
            const auto minimum_shift = accepted_refit ? 0. : .25 * radius;
            // Rebase wide scalar fits before over-solving a local
            // model. The exact energy and gradient still gate every step.
            const auto iterations = select_refit ? 6UZ : fit_limit;
            fit(version, panels, iterations, minimum_shift);
            if (!context.MaxCount(model_shift >= minimum_shift)) {
              return;
            }
            // A previously computed diagonal only seeds the subspace
            // and preconditions residuals. Model actions use new panels.
            reuse_diagonal = refit_diagonal.Size() && report.microsteps;
            constexpr auto kRefits = 2UZ;
            Buffer<T> local_origin, previous_direction;
            try {
              if (select_refit) {
                context.Validate([&] {
                  previous_direction = AllocateSolverBuffer<T>(resource, m);
                });
              }
              for (auto repeat = 0UZ; repeat < kRefits; ++repeat) {
                std::ranges::fill(step, T{});
                double shift = 0.;
                for (auto k : wmk_indices.first(internal_count)) {
                  auto& value = step[k];
                  value = direction[k];
                  shift = std::hypot(shift, value);
                }
                if (!context.MaxCount(shift >= 1e-3)) {
                  break;
                }
                const auto previous_gain = total.reduction;
                const auto previous_steps = report.microsteps;
                if (select_refit) {
                  std::ranges::copy(direction,
                                    previous_direction.Span().begin());
                }
                // The exact trial matrix is scratch until the proposal
                // is selected, so keep the last selected origin intact.
                const auto absolute = Matrix(next);
                context.Validate([&] {
                  if (!local_origin.Size()) {
                    local_origin =
                        AllocateSolverBuffer<T>(resource, rotation.size());
                    wmk_trial_origin =
                        AllocateSolverBuffer<T>(resource, rotation.size());
                    FillInto(Matrix(local_origin.Span()), T{});
                    for (auto k = 0UZ; k < r; ++k) {
                      Matrix(local_origin.Span()).At({k, k}) = T{1};
                    }
                  }
                  const auto local = Matrix(local_origin.Span());
                  const auto output =
                      select_refit ? absolute : Matrix(wmk_trial_origin.Span());
                  chart.RotateInto(local.AsConst(),
                                   NDArray<const T, 1>(step, {m}), output);
                  CopyInto(output.AsConst(), local);
                  rebase = local.AsConst();
                  MatmulInto(Matrix(rotation).AsConst(), rebase, output);
                });
                WithRebasedWMKPanels(
                    panels, rebase, occupied, resource, work.AvailableBytes(),
                    context, [&](auto transformed) {
                      const auto output =
                          select_refit
                              ? absolute.AsConst()
                              : Matrix(wmk_trial_origin.Span()).AsConst();
                      fit(MCSCFMixedVersion(reference, output), transformed,
                          iterations);
                    });
                if (select_refit) {
                  if (context.MaxCount(!(total.reduction > previous_gain))) {
                    if (!repeat) {
                      wmk_trial_origin = {};
                    }
                    std::ranges::copy(previous_direction.Span(),
                                      direction.begin());
                    total.reduction = previous_gain;
                    report.microsteps = previous_steps;
                    context.Broadcast(std::span(&total.reduction, 1), 0);
                    return;
                  }
                  CopyInto(absolute.AsConst(), Matrix(wmk_trial_origin.Span()));
                }
              }
              if (rebase.Size() && !context.MaxCount(total.reduction <= 0.)) {
                context.Broadcast(std::span(&total.reduction, 1), 0);
                return;
              }
            } catch (const ArrayError& error) {
              if (error.Code() != ArrayErrorCode::kWorkspace &&
                  (!origin_lost || error.Code() != ArrayErrorCode::kNumeric)) {
                throw;
              }
            }
            rebase = {};
            wmk_trial_origin = {};
            model_origin = result.energy;
            refit_diagonal = {};
            reuse_diagonal = false;
          }
        }
        fit(version, panels,
            fixed ? options.fixed_ci_restart_microsteps : fit_limit);
      };
      const auto* accepted = result.frame ? &*result.frame : nullptr;
      WithMixed<true>(accepted, 0, internal, build);
      if (fixed) {
        result.fixed_ci_model_evaluations += total.solves;
        result.fixed_ci_microsteps += total.microsteps;
        restart_reduction = total.reduction;
        return total.microsteps != 0;
      }
      FinishActive(false, true);
      if (internal) {
        result.wmk_internal_steps += total.microsteps;
        result.wmk_internal_solves += total.solves;
        result.wmk_internal_reduction = total.reduction;
      } else {
        result.wmk.microsteps += total.microsteps;
        result.wmk.solves += total.solves;
        result.wmk.reduction = total.reduction;
      }
      result.wmk.updates += total.updates;
      result.wmk.actions += total.actions;
      return wmk_trial_origin.Size() || report.microsteps != 0 ||
             (joint_spinor_fit && !internal && total.reduction > 0.);
    }

    bool Extrapolate() {
      const auto& mix_space = macro->space;
      const MixingOptions diis_options{.coefficient_limit = 20.,
                                       .execution = {}};

      auto x = mix_direction;
      context.Validate([&] {
        if (context.Rank() != 0) {
          return;
        }
        std::ranges::fill(x, T{});
        const auto basis = Matrix(rotation).AsConst();
        const auto local = Matrix(mix_local);
        const auto temp = Matrix(mix_temp);
        const auto error = Matrix(mix_error);
        const auto flat = [&](auto block) {
          return NDArray<T, 1>(block.Storage(), {rotation.size()});
        };
        const auto generator = [&](std::span<const T> x) {
          FillInto(local, T{});
          for (auto i = 0UZ; i < singles.Size(); ++i) {
            const auto [to, from] = singles.Span()[i];
            T value{};
            if constexpr (kDouble) {
              const auto [k, real, imaginary] = links.Span()[i];
              value = T(real * x[k].real(), imaginary * x[k].imag());
            } else {
              value = x[i];
            }
            local.At({to, from}) = value;
            local.At({from, to}) = -ArrayConjugate(value);
          }
        };
        generator(coupling);
        MatmulInto(basis, local.AsConst(), temp);
        MatmulInto(temp.AsConst(), basis.Adjoint(), error);
        if (diis) {
          generator(direction);
          const NDArray<T, 2> candidate(diis->Candidate().Storage(), {r, r});
          // Mix updated frames R(I+K); fitting only K can cancel the
          // step.
          MatmulInto(basis, local.AsConst(), candidate);
          CopyInto(basis, candidate, T{1}, T{1});
          history = PushStagedMixingHistoryInto(*diis, history,
                                                flat(error).AsConst());
          if (!DIISInto(*diis, history, flat(error), diis_options)
                   .extrapolated) {
            return;
          }
          MatmulInto(basis.Adjoint(), error.AsConst(), local);
        } else {
          const auto previous = Matrix(prev_basis);
          const auto old_error = Matrix(prev_error);
          const auto displacement = Matrix(qn_secant);
          if (have_previous) {
            MatmulInto(basis, previous.Adjoint(), temp);
            CopyInto(temp.AsConst(), displacement, T{.5});
            CopyInto(temp.Adjoint(), displacement, T{-.5}, T{1});
            CopyInto(error.AsConst(), local);
            CopyInto(old_error.AsConst(), local, T{-1}, T{1});
            const auto update = PushBFGSHistoryInto(
                mix_space, *qn, secants, flat(displacement).AsConst(),
                flat(local).AsConst());
            secants = update.accepted ? update.history : BFGSHistory{};
          }
          CopyInto(basis, previous);
          CopyInto(error.AsConst(), old_error);
          have_previous = true;
          if (!secants.size) {
            return;
          }
          generator(direction);
          MatmulInto(basis, local.AsConst(), temp);
          const auto negative_base = Matrix(qn_base);
          MatmulInto(temp.AsConst(), basis.Adjoint(), negative_base, {}, T{-1});
          const auto g = flat(error).AsConst();
          const auto b = flat(negative_base).AsConst();
          const auto gg = mix_space.Dotc(g, g);
          const auto gb = mix_space.Dotc(g, b);
          if (!(gg > 0. && gb > 0. && std::isfinite(gg) && std::isfinite(gb))) {
            secants = {};
            return;
          }
          // SPD inverse seed with H0*g = -k_SCI.
          const auto inverse = [&](auto v, auto out) {
            mix_space.Copy(v, out);
            mix_space.Scale(gb / gg, out);
            mix_space.Axpy(-(gb / gg) * (mix_space.Dotc(g, v) / gg), g, out);
            mix_space.Axpy(mix_space.Dotc(b, v) / gb, b, out);
          };
          if (!BFGSDirectionInto(mix_space, *qn, secants, inverse, g,
                                 flat(displacement))
                   .output_valid) {
            secants = {};
            return;
          }
          MatmulInto(basis.Adjoint(), displacement.AsConst(), temp);
          MatmulInto(temp.AsConst(), basis, local);
        }
        auto physical = kDouble ? physical_gradient : x;
        for (auto i = 0UZ; i < singles.Size(); ++i) {
          const auto [to, from] = singles.Span()[i];
          physical[i] =
              (local.At({to, from}) - ArrayConjugate(local.At({from, to}))) *
              .5;
        }
        if constexpr (kDouble) {
          MCSCFPullSinglesGradientInto(links.Span(), physical, x);
        }
        if (qn) {
          // Keep the secant correction local to the singles-model step.
          const auto basic = direction;
          double base_norm = 0., correction = 0.;
          for (auto i = 0UZ; i < m; ++i) {
            base_norm = std::hypot(base_norm, std::abs(basic[i]));
            correction = std::hypot(correction, std::abs(x[i] - basic[i]));
          }
          if (!std::isfinite(correction) || correction == 0.) {
            std::ranges::fill(x, T{});
            return;
          }
          const auto fraction = std::min(1., .5 * base_norm / correction);
          for (auto i = 0UZ; i < m; ++i) {
            x[i] = basic[i] + fraction * (x[i] - basic[i]);
          }
        }
        double norm = 0., slope = 0.;
        for (auto i = 0UZ; i < m; ++i) {
          norm = std::hypot(norm, std::abs(x[i]));
          slope += std::real(ArrayConjugate(coupling[i]) * x[i]);
        }
        if (!std::isfinite(norm) || !std::isfinite(slope) || slope >= 0) {
          std::ranges::fill(x, T{});
        } else if (norm > radius) {
          for (auto& value : x) {
            value *= radius / norm;
          }
        }
      });
      if (context.Size() > 1) {
        context.Broadcast(x, 0);
      }
      return std::ranges::any_of(x, [](T value) { return value != T{}; });
    }

    bool TryStep(bool internal, std::span<const T> proposal, std::size_t lines,
                 bool fixed = false, std::size_t first_line = 0,
                 NDArray<const T, 2> trial_origin = {},
                 bool convergence_step = false) {
      restart_density = {};
      origin_density = {};
      for (auto line = first_line; line < lines; ++line) {
        const auto scale = std::ldexp(1., -as<int>(line));
        for (auto k = 0UZ; k < m; ++k) {
          const auto proposed = scale * proposal[k];
          if constexpr (kDouble) {
            step[k] = proposed;
          } else {
            step[k] = fixed || algorithm == MCSCFAlgorithm::kWMK ||
                              signs.Span()[k] > 0
                          ? proposed
                          : -ArrayConjugate(proposed);
          }
        }
        chart.RotateInto(
            trial_origin.Size() ? trial_origin : Matrix(rotation).AsConst(),
            NDArray<const T, 1>(step, {m}), Matrix(next));
        const auto retained_frame = result.frame ? result.frame->Bytes() : 0;
        std::optional<CITrialOrbitals<T>> trial;
        Buffer<T> overlap;
        if (!context.AgreePrepared([&] {
              if (std::ranges::equal(next, rotation)) {
                return false;
              }
              ArrayRequire(retained_frame <= work.AvailableBytes(),
                           ArrayErrorCode::kWorkspace);
              trial.emplace(reference, Matrix(next).AsConst(),
                            MethodLimit() - retained_frame, result.light_speed);
              overlap = AllocateSolverBuffer<T>(resource, ArrayMultiply(o, o));
              const NDArray<T, 2> cross(overlap.Span(), {o, o});
              for (auto p = 0UZ; p < o; ++p) {
                for (auto q = 0UZ; q < o; ++q) {
                  T value{};
                  for (auto j = 0UZ; j < r; ++j) {
                    value +=
                        ArrayConjugate(Matrix(rotation).At({j, occupied[p]})) *
                        Matrix(next).At({j, occupied[q]});
                  }
                  cross.At({p, q}) = value;
                }
              }
              return true;
            })) {
          return false;
        }
        std::array<MCSCFRootReport, n> reports{};
        const auto slack = 8 * std::numeric_limits<double>::epsilon() *
                           std::abs(result.energy);
        const auto prediction = fixed      ? restart_reduction
                                : internal ? result.wmk_internal_reduction
                                           : result.wmk.reduction;
        const auto polish_slack = fixed ? 0. : StationaryRoundoff();
        const auto minimum_reduction =
            convergence_step
                ? -std::min(
                      (compact_kr_fit || run.fitted_sa) ? 16 * slack : slack,
                      options.energy_tolerance)
            : polish_slack ? -polish_slack
            : (fixed || algorithm == MCSCFAlgorithm::kWMK) && line == 0 &&
                    !(prediction <= 100 * slack)
                ? .05 * prediction
                : -slack;
        const auto good = Evaluate(&*trial, {overlap.Span(), {o, o}}, reports,
                                   run.trial_coefficients, trial_coupling,
                                   trial_direction, minimum_reduction);
        const auto proposed = Energy(reports);
        const auto reduction = result.energy - proposed;
        const auto trial_gradient_within = [&](double tolerance) {
          return !context.MaxCount(std::ranges::any_of(
              trial_coupling,
              [&](auto value) { return !(2 * std::abs(value) <= tolerance); }));
        };
        // An unresolved energy difference still needs physical progress.
        const bool roundoff_progress =
            (kSpatial || wide_kr_stp) && !kDMRG &&
            algorithm != MCSCFAlgorithm::kWMK && good && reduction < -slack &&
            -reduction <= std::min(4 * slack, options.energy_tolerance) &&
            trial_gradient_within(
                std::max(options.gradient_tolerance, .8 * result.gradient_max));
        if (good && (reduction >= minimum_reduction || roundoff_progress) &&
            (!convergence_step ||
             (std::abs(reduction) <= options.energy_tolerance &&
              trial_gradient_within(options.gradient_tolerance))) &&
            (!polish_slack || reduction > slack ||
             trial_gradient_within(
                 std::max(options.gradient_tolerance,
                          noise_progress * result.gradient_max)))) {
          const auto previous_gradient = result.gradient_max;
          if (fixed && algorithm == MCSCFAlgorithm::kWMK &&
              context.MaxCount(
                  std::ranges::any_of(trial_coupling, [&](auto value) {
                    return 2 * std::abs(value) > .8 * previous_gradient;
                  }))) {
            // A downhill frozen-CI step can still stall the coupled
            // gradient. Keep the accepted frame for the WMK proposal.
            restart_window = std::min(restart_window, .5 * previous_gradient);
            restart_density = {};
            FinishActive(false);
            ++result.rejected_steps;
            continue;
          }
          FinishActive(true);
          result.energy_change = proposed - result.energy;
          if (algorithm == MCSCFAlgorithm::kWMK && !internal && !fixed) {
            result.wmk_actual_reduction = -result.energy_change;
            result.wmk_step_scale = scale;
          }
          result.energy = proposed;
          result.roots = reports;
          result.frame = std::move(trial);
          std::swap(result.coefficients, run.trial_coefficients);
          std::swap(rotation, next);
          std::swap(coupling, trial_coupling);
          std::swap(direction, trial_direction);
          UpdateNorms();
          // Small energy gains can hide a slow relaxed gradient when
          // the orbital step omits the CI response.
          if (fixed && algorithm != MCSCFAlgorithm::kWMK &&
              context.MaxCount(result.gradient_max > .8 * previous_gradient)) {
            restart_window = std::min(restart_window, .5 * previous_gradient);
            restart_density = {};
          }
          return true;
        }
        FinishActive(false);
        origin_density = {};
        ++result.rejected_steps;
      }
      return false;
    }

    void Optimize() {
      Prepare();
      const bool diis_enabled = macro->diis.has_value();
      const bool qn_enabled = macro->qn.has_value();
      const auto try_base_step = [&](bool internal,
                                     std::size_t first_line = 0) {
        return TryStep(internal, direction, options.max_backtracks, false,
                       first_line);
      };
      const auto polish_stationary = [&] {
        double cap = .25;
        if constexpr (RootTraits<n>::kWideKRExact) {
          if (wide_kr_stp) {
            // The wide virtual spectrum makes a bare gradient step stiff.
            const auto [low, high] = std::ranges::minmax(reference.Energies());
            cap /= std::max(1., high - low);
          }
        }
        const auto scale = -std::min(
            cap, .5 * radius / result.gradient_rms / std::sqrt(as<double>(m)));
        for (auto k = 0UZ; k < m; ++k) {
          const auto g = coupling[k];
          if constexpr (kDouble) {
            direction[k] = scale * g;
          } else {
            direction[k] =
                scale * (signs.Span()[k] > 0 ? g : -ArrayConjugate(g));
          }
          if (joint_spinor_fit) {
            // Both partners of a Kramers rotation have the same HF gap.
            const auto [p, q] = chart.Pairs()[k];
            const auto energies = reference.Energies();
            direction[k] /= std::max(1., std::abs(energies[p] - energies[q]));
          }
        }
        result.wmk.reduction = 0.;
        return TryStep(false, direction, options.max_backtracks, false, 0, {},
                       true);
      };
      bool ready = false;
      try {
        constexpr auto kInitialReduction =
            -std::numeric_limits<double>::infinity();
#if defined(AUTOQC_USE_HDF5)
        if (!options.restart_checkpoint.empty()) {
          const auto initial =
              reference.Coefficients().SliceAxis(1, NDArraySlice::Range(0, r));
          const auto shape = std::array{initial.shape()[0], r};
          Buffer<T> saved, product;
          context.Validate([&] {
            saved = AllocateSolverBuffer<T>(resource, ArrayProduct(shape));
            product = AllocateSolverBuffer<T>(resource, saved.Size());
          });
          const NDArray<T, 2> mo(saved.Span(), shape),
              sm(product.Span(), shape);
          if constexpr (kDMRG) {
            LoadMCSCFCheckpoint(options.restart_checkpoint, result, levels, mo,
                                context, resource, run.driver.dmrg_);
          } else {
            LoadMCSCFCheckpoint(options.restart_checkpoint, result, levels, mo,
                                context, resource);
          }
          context.Validate([&] {
            MatmulInto(reference.Overlap(), mo.AsConst(), sm);
            const auto left = initial.Adjoint();
            auto packing = AllocateSolverBuffer<T>(
                resource, MatmulWorkspace(left, sm, Matrix(rotation)));
            MatmulInto(left, sm.AsConst(), Matrix(rotation), packing.Span());
            for (auto frozen : occupied.first(result.frozen)) {
              for (auto row = 0UZ; row < r; ++row) {
                const auto expected =
                    run.driver.initial_
                        ? run.driver.initial_->Rotation().At({row, frozen})
                        : T(row == frozen);
                ArrayRequire(std::abs(Matrix(rotation).At({row, frozen}) -
                                      expected) <= 1e-10,
                             ArrayErrorCode::kLayout);
              }
            }
            result.frame.emplace(reference, Matrix(rotation).AsConst(),
                                 MethodLimit(), result.light_speed);
            const auto exact = result.frame->Coefficients(reference);
            for (auto i = 0UZ; i < saved.Size(); ++i) {
              const auto value = exact.Storage()[i];
              ArrayRequire(std::abs(value - saved.Span()[i]) <=
                               1e-10 * std::max(1., std::abs(value)),
                           ArrayErrorCode::kLayout);
            }
          });
          product = {};
          saved = {};
          Buffer<T> cross;
          context.Validate([&] {
            cross = AllocateSolverBuffer<T>(resource, ArrayMultiply(o, o));
            FillInto(NDArray<T, 1>(cross.Span(), {cross.Size()}), T{});
            for (auto i = 0UZ; i < o; ++i) {
              cross.Span()[i * o + i] = T{1};
            }
          });
          std::array<MCSCFRootReport, n> reports{};
          context.Require(Evaluate(&*result.frame, {cross.Span(), {o, o}},
                                   reports, run.trial_coefficients, coupling,
                                   direction, kInitialReduction),
                          ArrayErrorCode::kNumeric);
          context.Validate([&] {
            for (auto i = 0UZ; i < n; ++i) {
              const auto prior = result.roots[i].energy;
              const auto tolerance =
                  std::max(kDMRG ? options.dmrg_energy_accuracy : 0.,
                           1e-10 * std::max(1., std::abs(prior)));
              ArrayRequire(std::abs(reports[i].energy - prior) <= tolerance,
                           ArrayErrorCode::kNumeric);
            }
          });
          FinishActive(true);
          result.roots = reports;
          std::swap(result.coefficients, run.trial_coefficients);
        }
#endif
        if (options.restart_checkpoint.empty()) {
          if (run.driver.initial_) {
            context.Validate([&] {
              result.frame.emplace(reference, Matrix(rotation).AsConst(),
                                   MethodLimit(), result.light_speed);
            });
          }
          context.Require(Evaluate(result.frame ? &*result.frame : nullptr, {},
                                   result.roots, result.coefficients, coupling,
                                   direction, kInitialReduction, true),
                          ArrayErrorCode::kNumeric);
          if (carry_ritz) {
            FinishActive(true);
          }
          if (cache_expansion) {
            expansion.Prepare(resource, work.AvailableBytes(), context);
          }
        }
        ready = true;
        result.energy = Energy(result.roots);
        UpdateNorms();
        const auto converged = [&] {
          return result.gradient_max <= options.gradient_tolerance &&
                 (result.iterations == 0 ||
                  std::abs(result.energy_change) <= options.energy_tolerance);
        };
        for (;;) {
          if (options.progress) {
            context.Validate([&] {
              if (context.Rank() == 0) {
                options.progress(result.iterations, result.energy,
                                 result.energy_change, result.gradient_max);
              }
            });
          }
          if (converged()) {
            result.status = MCSCFStatus::kConverged;
            break;
          }
          if (result.iterations == options.max_cycles) {
            break;
          }
          const auto macro_energy = result.energy;
          bool accepted = false;
          // On large singles charts the prepared step avoids building
          // the additional mixed integral panels for frozen-CI polishing.
          const bool base_first = restart_density.Size() &&
                                  m > 4 * kMCSCFWMKSubspace &&
                                  algorithm != MCSCFAlgorithm::kWMK;
          if (base_first) {
            auto snapshot = std::exchange(restart_density, {});
            accepted = TryStep(false, direction, 1);
            if (!accepted) {
              restart_density = std::move(snapshot);
            }
          }
          if (!accepted && restart_density.Size()) {
            bool proposed = false;
            try {
              proposed = WMKStep(false, true);
            } catch (const ArrayError& error) {
              if (error.Code() != ArrayErrorCode::kWorkspace) {
                throw;
              }
              restart_enabled = false;
            }
            if (proposed) {
              accepted = TryStep(false, restart_direction, 1, true);
              result.fixed_ci_restarts += accepted;
            } else {
              restart_density = {};
            }
          }
          if (!accepted && algorithm == MCSCFAlgorithm::kWMK &&
              result.gradient_max > 0. &&
              result.gradient_max <= options.gradient_tolerance) {
            accepted = polish_stationary();
          }
          if (!accepted && algorithm == MCSCFAlgorithm::kWMK) {
            const auto joint_first = [&] {
              // The joint fit includes internal rotations. Keep a
              // separate internal solve as a fallback after rejection.
              if (joint_scalar_fit) {
                return true;
              }
              // Near stationarity the internal energy gain alone can
              // be smaller than roundoff in the fitted spinor energy.
              if (run.fitted_spinor_ground && internal_count < m &&
                  StationaryRoundoff() > 0.) {
                return true;
              }
              if (run.spinor_fit) {
                return result.iterations > 0 && joint_spinor_fit;
              }
              if constexpr (RootTraits<n>::kMultistateSpinor ||
                            RootTraits<n>::kWideKRExact ||
                            RootTraits<n>::kSpinorSA) {
                return !run.dense_sa && joint_spinor_fit;
              }
              if constexpr (kSpatial && !kDMRG && Group::kOrder == 1 &&
                            n == 1) {
                if (result.iterations == 0 && internal_count &&
                    internal_count < m && m > kMCSCFWMKCompleteLimit &&
                    m <= kMCSCFWMKExtendedLimit && r <= 32 &&
                    options.wmk_microsteps >= 12) {
                  double squared = 0.;
                  for (auto k : wmk_indices.subspan(internal_count)) {
                    const auto component = std::abs(coupling[k]);
                    squared += component * component;
                  }
                  // shortcut: this generalized Fock skew cutoff is
                  // calibrated on a narrow range of scalar trajectories.
                  constexpr double kExternalRms = .006;
                  return !context.MaxCount(
                      !(squared <=
                        kExternalRms * kExternalRms * (m - internal_count)));
                }
              }
              return false;
            }();
            // A joint fit can finish the internal rotations. Limit the
            // warm start, leaving the fallback after rejection uncapped.
            auto internal_limit = options.wmk_microsteps;
            if (backend == MCSCFActiveBackend::kCASSCF && run.even_spinor &&
                internal_count < m && dimensions[0] <= 512) {
              internal_limit = std::min(internal_limit, 2UZ);
            }
            accepted = !joint_first &&
                       WMKStep(true, false, true, internal_limit) &&
                       try_base_step(true);
            if (!converged()) {
              bool rotated = compact_scalar_fit &&
                             options.wmk_microsteps == 12 &&
                             WMKStep(false, false, false, 6) &&
                             TryStep(false, direction, 1);
              if (!rotated && WMKStep(false)) {
                if (wmk_trial_origin.Size()) {
                  try {
                    rotated =
                        TryStep(false, direction, 1, false, 0,
                                Matrix(wmk_trial_origin.Span()).AsConst());
                  } catch (const ArrayError& error) {
                    if (error.Code() != ArrayErrorCode::kWorkspace) {
                      throw;
                    }
                  }
                  wmk_trial_origin = {};
                  accepted_refit |= rotated;
                  if (!rotated && WMKStep(false, false, false)) {
                    rotated = try_base_step(false);
                  }
                } else {
                  rotated = try_base_step(false);
                }
              }
              accepted |= rotated;
            }
            if (!accepted && joint_first) {
              accepted = WMKStep(true) && try_base_step(true);
            }
          } else if (!accepted) {
            int use_qn = qn_enabled && result.gradient_max <=
                                           options.super_ci_qn_start_gradient;
            if (qn_enabled && context.Size() > 1) {
              context.Broadcast(std::span(&use_qn, 1), 0);
            }
            if (qn_enabled && !use_qn) {
              secants = {};
              have_previous = false;
            }
            if ((diis_enabled || use_qn) && Extrapolate()) {
              accepted = TryStep(false, mix_direction, 1);
              if (accepted) {
                if (diis_enabled) {
                  ++result.diis_extrapolations;
                } else {
                  ++result.qn_steps;
                }
              } else {
                history = {};
                secants = {};
                have_previous = false;
              }
            }
            if (!accepted) {
              accepted = try_base_step(false, base_first ? 1UZ : 0UZ);
            }
          }
          if (!accepted) {
            result.status = MCSCFStatus::kStepRejected;
            break;
          }
          result.energy_change = result.energy - macro_energy;
          ++result.iterations;
        }
      } catch (...) {
        if constexpr (kDMRG) {
          if (ready) {
            FinishActive(false, true);
          } else {
            run.driver.dmrg_->ClearSectors();
          }
        }
        throw;
      }
    }
  };

  const HF& hf_;
  SCFResult<T> reference_;
  MCSCFOrbitals orbitals_;
  const PreparedOrbitals<T>* initial_ = nullptr;
  [[no_unique_address]] std::conditional_t<kDMRG, DMRG*, std::nullptr_t> dmrg_ =
      nullptr;
};

template <class HF, class Group, class Antiunitary, MCSCFActiveBackend backend,
          class DMRG, std::size_t n>
class MCSCF<HF, Group, Antiunitary, backend, DMRG, MCSCFStates<n>>
    : public MCSCF<HF, Group, Antiunitary, backend, DMRG> {
  using Driver = MCSCF<HF, Group, Antiunitary, backend, DMRG>;

 public:
  template <class Solver>
    requires std::constructible_from<Driver, const HF&,
                                     const SCFResult<typename HF::Scalar>&,
                                     MCSCFOrbitals, Solver>
  MCSCF(const HF& hf, const SCFResult<typename HF::Scalar>& reference,
        MCSCFOrbitals orbitals, Solver solver, const MCSCFStates<n>& targets)
      : Driver(hf, reference, orbitals, solver), targets_(targets.Targets()) {}

  using Driver::Run;

  MCSCF WithInitialOrbitals(
      const PreparedOrbitals<typename HF::Scalar>& prepared) const {
    return MCSCF(Driver::WithInitialOrbitals(prepared), targets_);
  }
  MCSCF WithInitialOrbitals(
      const PreparedOrbitals<typename HF::Scalar>&&) const = delete;

  template <MCSCFStrategy A = MCSCFAlgorithm>
  auto Run(A algorithm = MCSCFAlgorithm::kWMK,
           const MCSCFOptions& options = {}) const {
    return Driver::Run(targets_, algorithm, options);
  }

  template <MCSCFStrategy A = MCSCFAlgorithm>
  auto Run(ExecutionContext& context, A algorithm = MCSCFAlgorithm::kWMK,
           const MCSCFOptions& options = {}) const {
    return Driver::Run(context, targets_, algorithm, options);
  }

 private:
  MCSCF(Driver driver, MCSCFStates<n> targets)
      : Driver(std::move(driver)), targets_(std::move(targets)) {}
  MCSCFStates<n> targets_;
};

template <class HF>
MCSCF(const HF&, const SCFResult<typename HF::Scalar>&, MCSCFOrbitals)
    -> MCSCF<HF, NoSymmetry::GroupType>;

template <class HF, MCSCFActiveBackend backend, class Group, class Antiunitary>
MCSCF(const HF&, const SCFResult<typename HF::Scalar>&, MCSCFOrbitals,
      MCSCFExactSolver<backend, Group, Antiunitary>)
    -> MCSCF<HF, Group, Antiunitary, backend>;

template <class HF, MCSCFActiveBackend backend, class Group, class Antiunitary,
          std::size_t n>
MCSCF(const HF&, const SCFResult<typename HF::Scalar>&, MCSCFOrbitals,
      MCSCFExactSolver<backend, Group, Antiunitary>, const MCSCFStates<n>&)
    -> MCSCF<HF, Group, Antiunitary, backend, std::nullptr_t, MCSCFStates<n>>;

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
template <class HF, class Group, class Antiunitary, class Solver>
MCSCF(const HF&, const SCFResult<typename HF::Scalar>&, MCSCFOrbitals,
      MCSCFDMRG<Group, Antiunitary, Solver>)
    -> MCSCF<HF, Group, Antiunitary, MCSCFActiveBackend::kDMRG, Solver>;

template <class HF, class Group, class Antiunitary, class Solver, std::size_t n>
MCSCF(const HF&, const SCFResult<typename HF::Scalar>&, MCSCFOrbitals,
      MCSCFDMRG<Group, Antiunitary, Solver>, const MCSCFStates<n>&)
    -> MCSCF<HF, Group, Antiunitary, MCSCFActiveBackend::kDMRG, Solver,
             MCSCFStates<n>>;
#endif

template <class HF>
constexpr auto MCSCFReferenceSymmetry() {
  if constexpr (requires { typename HF::Model::SymmetryType; }) {
    return typename HF::Model::SymmetryType{};
  } else {
    return NoSymmetry{};
  }
}

template <class HF, class Spin, MCSCFActiveBackend backend, class Solver,
          class S = decltype(MCSCFReferenceSymmetry<HF>())>
using CASSCFDriver =
    MCSCF<HF, typename S::GroupType, typename S::AntiunitaryType, backend,
          Solver, void, Spin>;

// The HF binding, reference, prepared frame and optional DMRG solver are
// borrowed. The single-state convenience overload retains its result for
// post-CAS methods.
template <class HF, class Spin = NoSpinRestriction,
          MCSCFActiveBackend backend = MCSCFActiveBackend::kCASSCF,
          class Solver = std::nullptr_t>
class CASSCF : public CASSCFDriver<HF, Spin, backend, Solver> {
  using Driver = CASSCFDriver<HF, Spin, backend, Solver>;
  using S = decltype(MCSCFReferenceSymmetry<HF>());
  using T = typename HF::Scalar;
  using Result = MCSCFResult<1, T>;
  static constexpr bool kDMRG = backend == MCSCFActiveBackend::kDMRG;
  static_assert(std::same_as<Spin, NoSpinRestriction> ||
                (!kDMRG && std::same_as<T, double> &&
                 (std::same_as<Spin, FixedSz> ||
                  std::same_as<Spin, FixedTotalSpin>)));

  static MCSCFOrbitals Partition(const PreparedOrbitals<T>& active) {
    return {active.ActiveOrbitals(), active.InactiveOrbitals()};
  }

 public:
  CASSCF(const HF& hf, const SCFResult<T>& ref, MCSCFOrbitals space, Spin = {})
  requires(backend != MCSCFActiveBackend::kDMRG) : Driver(hf, ref, space) {}

  CASSCF(const HF& hf, const PreparedOrbitals<T>& active, Spin = {})
  requires(backend != MCSCFActiveBackend::kDMRG)
      : Driver(Driver(hf, active.Reference(), Partition(active))
                   .WithInitialOrbitals(active)) {}

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  CASSCF(const HF& hf, const SCFResult<T>& ref, MCSCFOrbitals space,
         Solver& solver)
  requires(backend == MCSCFActiveBackend::kDMRG)
      : Driver(hf, ref, space,
               MCSCFDMRG<typename S::GroupType, typename S::AntiunitaryType,
                         Solver>{solver}) {}

  CASSCF(const HF& hf, const PreparedOrbitals<T>& active, Solver& solver)
  requires(backend == MCSCFActiveBackend::kDMRG)
      : Driver(CASSCF(hf, active.Reference(), Partition(active), solver)
                   .WithInitialOrbitals(active)) {}
#endif
  template <class... Args>
  CASSCF(const HF&&, Args&&...) = delete;
  template <class... Args>
  CASSCF(const HF&, const PreparedOrbitals<T>&&, Args&&...) = delete;
  template <class... Args>
  CASSCF(const HF&, const SCFResult<T>&&, Args&&...) = delete;
  ~CASSCF() = default;
  CASSCF(const CASSCF&) = delete;
  CASSCF& operator=(const CASSCF&) = delete;
  using Driver::Run;

  const Result& LatestResult() const& {
    ArrayRequire(result_.has_value(), ArrayErrorCode::kLayout);
    ArrayRequire(result_->Converged(), ArrayErrorCode::kNumeric);
    return *result_;
  }
  const Result& LatestResult() const&& = delete;
  template <MCSCFStrategy A = MCSCFAlgorithm>
  const Result& Run(A algorithm = MCSCFAlgorithm::kWMK,
                    const MCSCFOptions& options = {}) & {
    Runtime runtime;
    ExecutionContext context(runtime, SCFLocalExecution(this->MeanField()));
    const auto& result = Run(context, algorithm, options);
    context.Close();
    runtime.Shutdown();
    return result;
  }
  template <MCSCFStrategy A = MCSCFAlgorithm>
  const Result& Run(ExecutionContext& context,
                    A algorithm = MCSCFAlgorithm::kWMK,
                    const MCSCFOptions& options = {}) & {
    result_ = Driver::Run(context, States(0), algorithm, options);
    context.Require(result_->Converged(), ArrayErrorCode::kNumeric);
    return *result_;
  }

 private:
  std::optional<Result> result_;
};

template <class HF, class Spin = NoSpinRestriction>
using STPCASSCF = CASSCF<HF, Spin, MCSCFActiveBackend::kSTP>;

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
template <class HF, class Solver>
using DMRGSCF =
    CASSCF<HF, NoSpinRestriction, MCSCFActiveBackend::kDMRG, Solver>;
#endif

}  // namespace autoqc
#endif  // AUTOQC_MCSCF_MCSCF_HPP
