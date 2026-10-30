#ifndef AUTOQC_SCF_DHF_HPP
#define AUTOQC_SCF_DHF_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <type_traits>

#include "orbitals/projection.hpp"
#include "scf/dirac.hpp"
#include "scf/driver.hpp"
#include "utils/msg.hpp"

namespace autoqc {

// PySCF's molecular-Mulliken variant of the energy-only Visscher model.
// overlap is the same RKB metric as density.frame (raw-view caller contract).
// Scratch contains one population per center; its contents are unspecified on
// failure. Inputs are never changed. No Fock/gradient correction is implied.
inline double DiracVisscherCorrection(
    const Mole& molecule, DensityView<std::complex<double>> density,
    NDArray<const std::complex<double>, 2> overlap, std::span<double> charges) {
  const auto mol = molecule.View();
  const auto frame =
      MakeAOFrame(mol, AoRepresentation::kSpinor, AOFrameLayout::kRkb,
                  density.frame.small_component_scale);
  const auto n = frame.dimension, m = n / 2, atoms = mol.centers.size();
  const std::array shape{n, n};
  ArrayRequire(density.frame == frame && !density.matrix.IsDistributed() &&
                   !overlap.IsDistributed() &&
                   std::ranges::equal(density.matrix.shape(), shape) &&
                   std::ranges::equal(overlap.shape(), shape),
               ArrayErrorCode::kLayout);
  ArrayRequire(charges.size() >= atoms, ArrayErrorCode::kWorkspace);
  charges = charges.first(atoms);
  ArrayCheckScratch(charges, density.matrix);
  ArrayCheckScratch(charges, overlap);
  CheckJKMoleculeOutput(mol, NDArray<double, 2>(charges, {atoms, 1}));
  SCFCheckHermitian(density.matrix);
  SCFCheckHermitian(overlap);
  const auto offsets =
      mol.layout.ao_loc[static_cast<std::size_t>(AoRepresentation::kSpinor)];
  for (std::size_t a = 0; a < atoms; ++a) {
    double population = 0;
    const auto first = offsets[mol.layout.atom_shell_offsets[a]];
    const auto last = offsets[mol.layout.atom_shell_offsets[a + 1]];
    for (std::size_t p = first; p < last; ++p) {
      for (std::size_t q = 0; q < m; ++q) {
        // Both matrices are in scaled RKB coordinates already.
        population += std::real(density.matrix.At({m + p, m + q}) *
                                overlap.At({m + q, m + p}));
      }
    }
    ArrayRequire(std::isfinite(population), ArrayErrorCode::kNumeric);
    charges[a] = population;
  }
  double energy = 0;
  for (std::size_t a = 0; a < atoms; ++a) {
    for (std::size_t b = 0; b < a; ++b) {
      const auto product = charges[a] * charges[b];
      if (product == 0) {
        continue;
      }
      const auto& x = mol.centers[a].position;
      const auto& y = mol.centers[b].position;
      const double distance = std::hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
      ArrayRequire(std::isfinite(distance) && distance >= 1e-5,
                   ArrayErrorCode::kNumeric);
      energy += product / distance;
    }
  }
  ArrayRequire(std::isfinite(energy), ArrayErrorCode::kNumeric);
  return energy;
}

// Non-Kramers-restricted four-component HF. The electronic spectral branch
// follows the self-consistent Fock; no fixed-hcore projector is substituted.
template <DiracOptions physical = DiracOptions{}>
class DHF final : public HartreeFock<DHF<physical>, std::complex<double>>,
                  public RkbSCFOrbitals {
 public:
  using Base = HartreeFock<DHF<physical>, std::complex<double>>;
  using Scalar = typename Base::Scalar;
  using Base::Frame;
  using Base::Identity;
  static_assert(RkbHamiltonian<physical>::kTerms.count > 0);
  static constexpr auto kOptions = physical;
  explicit DHF(const Mole& molecule) : Base(molecule) {}
  static constexpr std::size_t kChannels = 1, kJKChannels = 1;
  DHF& WithVisscherCorrection(bool enabled = true) {
    ArrayRequire(!enabled || !dirac_.with_ssss, ArrayErrorCode::kLayout);
    visscher_ = enabled;
    return *this;
  }
  bool HasVisscherCorrection() const {
    return visscher_;
  }
  // Zero disables staging; an explicit initial/restart density bypasses it.
  DHF& WithCoulombStaging(std::size_t max_cycles = 32) {
    coulomb_staging_cycles_ = max_cycles;
    return *this;
  }
  using RkbSCFOrbitals::ElectronicFirst;
  using RkbSCFOrbitals::FinishMetric;
  using RkbSCFOrbitals::Initialize;
  using RkbSCFOrbitals::PrepareMetric;
  using RkbSCFOrbitals::ShiftWeight;
  using RkbSCFOrbitals::SOSCFActive;
  using RkbSCFOrbitals::UpdateOrbitals;
  using RkbSCFOrbitals::ValidateOptions;
  const DiracOptions& Dirac() const {
    return dirac_;
  }
  AOFrame MakeFrame(MoleView molecule) const {
    return MakeAOFrame(molecule, AoRepresentation::kSpinor, AOFrameLayout::kRkb,
                       dirac_.SmallScale());
  }
  BasisDigest MakeIdentity() const {
    BasisHash hash;
    hash.Text("autoqc-self-consistent-rkb-electronic-branch-dhf-v1");
    for (auto byte : molecule_.View().state_hash) {
      hash.Byte(byte);
    }
    for (auto byte : Frame().identity) {
      hash.Byte(byte);
    }
    hash.Word(std::bit_cast<std::uint64_t>(dirac_.light_speed));
    hash.Word(static_cast<std::uint64_t>(dirac_.interaction));
    if (!dirac_.with_ssss) {
      hash.Text("omit-ssss");
    }
    if (visscher_) {
      hash.Text("molecular-mulliken-visscher-energy-v1");
    }
    return hash.Finish();
  }

  static void FockInto(SCFStateView<Scalar> state,
                       NDArray<const Scalar, 2> hcore,
                       std::span<const JKOutput<Scalar>> jk,
                       std::span<Scalar> effective) {
    CopyInto(hcore, state.Fock(0));
    CopyInto(jk[0].j, state.Fock(0), Scalar{1}, Scalar{1});
    CopyInto(jk[0].k, state.Fock(0), Scalar{-1}, Scalar{1});
    if (effective.data() != state.fock.data()) {
      std::ranges::copy(state.fock, effective.begin());
    }
  }
  template <class Consume>
  auto WithResponse(const SCFResult<Scalar>& reference, Consume&& consume,
                    std::size_t byte_limit = kMaxAllocation) const {
    ArrayRequire(reference.Report().converged, ArrayErrorCode::kNumeric);
    ArrayRequire(reference.Frame() == Frame() && reference.Channels() == 1 &&
                     reference.Identity() == Identity(),
                 ArrayErrorCode::kLayout);
    const auto& owned = reference.Molecule();
    const auto limit = std::min(
        {byte_limit, owned.MaxMemoryBytes(), molecule_.MaxMemoryBytes()});
    ArrayRequire(reference.Bytes() <= limit, ArrayErrorCode::kWorkspace);
    const auto available = limit - reference.Bytes();
    const auto allocator = owned.GetAllocator();
    Runtime runtime;
    ExecutionContext context(runtime);
    GtoRequest request(backend_, GtoOperator::kCoulomb,
                       AoRepresentation::kSpinor);
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const RkbJKPlan plan(owned.View(), request, algorithm_,
                         RkbHamiltonian<physical>{}, allocator, context,
                         available);
    RkbJKWorkspace jk(plan, 1, allocator);
    const auto elements =
        ArrayMultiply(2, ArrayMultiply(Frame().dimension, Frame().dimension));
    auto used = ArraySizeAdd(sizeof(plan), plan.ControlledBytes());
    used = ArraySizeAdd(used, ArraySizeAdd(sizeof(jk), jk.ControlledBytes()));
    used = ArraySizeAdd(used,
                        ArraySizeAdd(jk.ExternalPayloadBytes(),
                                     ArrayMultiply(elements, sizeof(Scalar))));
    ArrayRequire(used <= available, ArrayErrorCode::kWorkspace);
    auto values = GtoAllocate<Scalar>(allocator, elements);
    auto result =
        ConsumeResponse(reference.Frame(), plan.Frame(), jk, values.Span(),
                        available - used, std::forward<Consume>(consume));
    context.Close();
    runtime.Shutdown();
    return result;
  }

  // Explicit energy postprocessing, including for an unconverged snapshot.
  // Report().energy and all variational optimization/stability data stay
  // intact.
  double VisscherCorrection(const SCFResult<Scalar>& result) const {
    ArrayRequire(!dirac_.with_ssss && result.Frame() == Frame() &&
                     result.Identity() == Identity() && result.Channels() == 1,
                 ArrayErrorCode::kLayout);
    const auto& owned = result.Molecule();
    const auto atoms = owned.View().centers.size();
    const auto limit =
        std::min(owned.MaxMemoryBytes(), molecule_.MaxMemoryBytes());
    ArrayRequire(
        result.Bytes() <= limit &&
            ArrayMultiply(atoms, sizeof(double)) <= limit - result.Bytes(),
        ArrayErrorCode::kWorkspace);
    auto charges = GtoAllocate<double>(owned.GetAllocator(), atoms);
    return DiracVisscherCorrection(
        owned, {result.Frame(), result.Density(), DensitySymmetry::kHermitian},
        result.Overlap(), charges.Span());
  }

  SCFResult<Scalar> Run() const {
    return RunWithOptimizer(nullptr);
  }
  SCFResult<Scalar> RunWithSMH(SMHMicroOptions options = {},
                               std::size_t start_cycle = 3) const {
    options.Validate();
    ArrayRequire(!options_.soscf, ArrayErrorCode::kLayout);
    (void)ArrayMultiply(options_.max_cycles,
                        ArraySizeAdd(options.max_iterations, 1));
    const auto prepare_micro = [&](const Mole& owned, const auto& problem,
                                   auto filling, Allocator allocator,
                                   std::size_t limit, auto&& iterate) {
      return Base::WithSMHMicro(options, start_cycle, owned, problem, filling,
                                allocator, limit, iterate, *this);
    };
    return RunWithOptimizer(nullptr, nullptr, nullptr, prepare_micro);
  }
  template <class Prepare>
  SCFResult<Scalar> RunWithJK(const Prepare& prepare) const {
    return RunWithOptimizer(nullptr, prepare);
  }
  template <class WeightOptimizer>
  SCFResult<Scalar> RunWithMixingOptimizer(WeightOptimizer& weights) const {
    return RunWithOptimizer(nullptr, nullptr, weights);
  }
  template <class Optimizer, class Prepare = std::nullptr_t,
            class WeightOptimizer = std::nullptr_t,
            class MicroPrepare = std::nullptr_t>
  SCFResult<Scalar> RunWithOptimizer(
      const Optimizer& optimizer, const Prepare& prepare = nullptr,
      WeightOptimizer&& weight_optimizer = nullptr,
      const MicroPrepare& prepare_micro = nullptr) const {
    ValidateOptions(options_);
    if constexpr (!std::is_same_v<Optimizer, std::nullptr_t>) {
      ArrayRequire(!options_.soscf && options_.damping == 0,
                   ArrayErrorCode::kLayout);
    }
    (void)dirac_.SmallScale();
    ArrayRequire(!restart_identity_ || *restart_identity_ == Identity(),
                 ArrayErrorCode::kLayout);
    const auto frame = Frame();
    ValidateInitialDensity(frame);
    const auto electrons = molecule_.View().electrons;
    ArrayRequire(electrons <= frame.dimension / 2, ArrayErrorCode::kShape);
    if (electrons % 2) {
      msg::println<2>(
          stderr,
          "DHF: odd-electron non-Kramers state; time-reversal symmetry is not "
          "imposed.");
    }
    const std::array filling{
        SCFOccupation{static_cast<std::size_t>(electrons), 0, 1}};
    auto result = SCFResult<Scalar>(
        molecule_, 1, frame, Identity(),
        [&](const Mole& owned, NDArray<Scalar, 2> overlap,
            NDArray<Scalar, 2> hcore, SCFStateView<Scalar> state) {
          const auto allocator = owned.GetAllocator();
          const auto n = frame.dimension, count = ArrayMultiply(n, n);
          Runtime runtime;
          ExecutionContext context(runtime);
          GtoRequest request(backend_, GtoOperator::kOverlap,
                             AoRepresentation::kSpinor);
          request.memory_mode = GtoMemoryMode::kAllowExternal;
          RkbOneBodyInto(owned.View(), request, dirac_, overlap, hcore,
                         allocator, context);
          request.op = GtoOperator::kCoulomb;
          std::size_t consumed = 0;
          bool completed = false;
          auto execute = [&](const AOFrame& integral_frame, auto& jk) {
            if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
              ArrayRequire(++consumed == 1, ArrayErrorCode::kLayout);
            }
            ArrayRequire(integral_frame == frame, ArrayErrorCode::kLayout);
            using Workspace = std::remove_reference_t<decltype(jk)>;
            auto values =
                GtoAllocate<Scalar>(allocator, ArrayMultiply(2, count));
            const std::array outputs{JKOutput<Scalar>{
                NDArray<Scalar, 2>(values.Span().first(count), {n, n}),
                NDArray<Scalar, 2>(values.Span().subspan(count), {n, n})}};
            const SCFProblemView<Scalar> problem{
                frame, overlap.AsConst(), hcore.AsConst(),
                NuclearRepulsion(owned.View())};
            auto charges = GtoAllocate<double>(
                allocator, visscher_ ? owned.View().centers.size() : 0);
            struct FockBuilder {
              const Mole& molecule;
              AOFrame frame;
              Workspace& jk;
              std::span<const JKOutput<Scalar>> outputs;
              NDArray<const Scalar, 2> hcore, overlap;
              std::span<double> charges;
              bool corrected;
              DiracCoulombLevel level = DiracCoulombLevel::kSSSS;
              void operator()(SCFStateView<Scalar> current,
                              std::span<Scalar> effective) const {
                const std::array densities{
                    DensityView<Scalar>{frame, current.Density(0).AsConst(),
                                        DensitySymmetry::kHermitian}};
                if constexpr (!std::is_same_v<Workspace, RkbJKWorkspace>) {
                  CheckJKBindings(
                      frame, 1, std::span<const DensityView<Scalar>>(densities),
                      outputs, true, true, GtoWrite::kAssign);
                }
                jk.Compute(densities, outputs, true, true, GtoWrite::kAssign,
                           level);
                DHF::FockInto(current, hcore, outputs, effective);
              }
              std::optional<double> EnergyCorrection(
                  SCFStateView<Scalar> current) const {
                if (!corrected) {
                  return std::nullopt;
                }
                return DiracVisscherCorrection(
                    molecule,
                    {frame, current.Density(0).AsConst(),
                     DensitySymmetry::kHermitian},
                    overlap, charges);
              }
            };
            const FockBuilder build{
                owned,          frame,           jk,
                outputs,        hcore.AsConst(), overlap.AsConst(),
                charges.Span(), visscher_};
            bool guess_density =
                guess_density_ ||
                (!initial_density_.Size() && guess_ != InitialGuessKind::kCore);
            InitialGuessReport guess_report;
            if (initial_density_.Size()) {
              std::ranges::copy(initial_density_.Span(), state.density.begin());
            } else if (guess_density) {
              const auto guess = MakeInitialGuess<Scalar>(
                  owned, frame, 1, request, guess_, options_.overlap_cutoff, {},
                  &guess_report);
              std::ranges::copy(guess.Span(), state.density.begin());
            }
            SCFReport preliminary;
            bool have_density = initial_density_.Size() != 0 || guess_density;
            if (coulomb_staging_cycles_ && !initial_density_.Size()) {
              for (auto level :
                   {DiracCoulombLevel::kLLLL, DiracCoulombLevel::kSSLL}) {
                if (level == DiracCoulombLevel::kSSLL && !dirac_.with_ssss) {
                  break;
                }
                auto controls = options_;
                controls.max_cycles = coulomb_staging_cycles_;
                controls.energy_tolerance =
                    level == DiracCoulombLevel::kLLLL ? 1e-2 : 1e-3;
                controls.gradient_tolerance = controls.density_tolerance = .1;
                controls.soscf.reset();
                // Each phase releases its driver scratch before preparing the
                // next.
                SCFWorkspace<Scalar> stage(n, 1, allocator, controls,
                                           owned.MaxMemoryBytes());
                auto phase_build = build;
                phase_build.level = level;
                const auto report = stage.Run(
                    problem, filling, state, phase_build, have_density, *this,
                    static_cast<SCFSOSCFWorkspace<Scalar>*>(nullptr), nullptr,
                    nullptr, guess_density, weight_optimizer);
                ++preliminary.dirac_preliminary_stages;
                preliminary.dirac_preliminary_fock_calls =
                    ArraySizeAdd(preliminary.dirac_preliminary_fock_calls,
                                 report.exact_fock_calls);
                preliminary.dirac_preliminary_iterations =
                    ArraySizeAdd(preliminary.dirac_preliminary_iterations,
                                 report.iterations);
                preliminary.dirac_preliminary_converged &= report.converged;
                have_density = true;
                guess_density = false;
              }
            }
            SCFWorkspace<Scalar, !std::is_same_v<MicroPrepare, std::nullptr_t>>
                workspace(n, 1, allocator, options_, owned.MaxMemoryBytes());
            std::optional<SCFSOSCFWorkspace<Scalar>> soscf;
            if (options_.soscf) {
              soscf.emplace(n, 1, allocator, *options_.soscf, *this,
                            owned.MaxMemoryBytes() - workspace.Bytes());
            }
            const auto iterate = [&](auto&& micro) {
              if constexpr (std::is_same_v<Optimizer, std::nullptr_t>) {
                return workspace.Run(
                    problem, filling, state, build, have_density, *this,
                    soscf ? &*soscf : nullptr, nullptr, nullptr, guess_density,
                    weight_optimizer, micro);
              } else {
                const auto response = [&](const AOFrame& density_frame,
                                          NDArray<const Scalar, 3> d,
                                          NDArray<Scalar, 3> f) {
                  ArrayRequire(density_frame == frame, ArrayErrorCode::kLayout);
                  const std::array densities{DensityView<Scalar>{
                      frame, NDArray<const Scalar, 2>(d.Storage(), {n, n}),
                      DensitySymmetry::kHermitian}};
                  if constexpr (!std::is_same_v<Workspace, RkbJKWorkspace>) {
                    CheckJKBindings(
                        frame, 1,
                        std::span<const DensityView<Scalar>>(densities),
                        std::span<const JKOutput<Scalar>>(outputs), true, true,
                        GtoWrite::kAssign);
                  }
                  jk.Compute(densities, outputs, true, true, GtoWrite::kAssign,
                             DiracCoulombLevel::kSSSS);
                  NDArray<Scalar, 2> output(f.Storage(), {n, n});
                  CopyInto(outputs[0].j, output);
                  CopyInto(outputs[0].k, output, Scalar{-1}, Scalar{1});
                };
                return workspace.Run(
                    problem, filling, state, build, have_density, *this,
                    static_cast<SCFSOSCFWorkspace<Scalar>*>(nullptr), response,
                    [&](std::size_t rank, auto&& iterate) {
                      return optimizer(
                          state, Identity(), rank, *this, allocator,
                          owned.MaxMemoryBytes() - workspace.Bytes(), iterate);
                    },
                    guess_density, weight_optimizer, micro);
              }
            };
            auto report = [&] {
              if constexpr (std::is_same_v<MicroPrepare, std::nullptr_t>) {
                return iterate(nullptr);
              } else {
                const auto available =
                    std::min(owned.ResourceOwner()->AvailableBytes(),
                             owned.MaxMemoryBytes() - workspace.Bytes());
                const auto external = jk.ExternalPayloadBytes();
                ArrayRequire(external <= available, ArrayErrorCode::kWorkspace);
                return prepare_micro(owned, problem, filling, allocator,
                                     available - external, iterate);
              }
            }();
            report.initial_guess = guess_report;
            report.dirac_preliminary_stages =
                preliminary.dirac_preliminary_stages;
            report.dirac_preliminary_fock_calls =
                preliminary.dirac_preliminary_fock_calls;
            report.dirac_preliminary_iterations =
                preliminary.dirac_preliminary_iterations;
            report.dirac_preliminary_converged =
                preliminary.dirac_preliminary_converged;
            if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
              completed = true;
            }
            return report;
          };
          const auto report = [&] {
            if constexpr (std::is_same_v<Prepare, std::nullptr_t>) {
              const RkbJKPlan plan(owned.View(), request, algorithm_,
                                   RkbHamiltonian<physical>{}, allocator,
                                   context);
              RkbJKWorkspace jk(plan, 1, allocator);
              return execute(plan.Frame(), jk);
            } else {
              return prepare(owned, request, algorithm_,
                             RkbHamiltonian<physical>{}, context,
                             std::size_t{1}, execute);
            }
          }();
          if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
            ArrayRequire(consumed == 1 && completed, ArrayErrorCode::kLayout);
          }
          context.Close();
          runtime.Shutdown();
          return report;
        });
    latest_result_ = result;
    return result;
  }

 private:
  using Base::algorithm_;
  using Base::backend_;
  using Base::ConsumeResponse;
  using Base::guess_;
  using Base::guess_density_;
  using Base::initial_density_;
  using Base::latest_result_;
  using Base::molecule_;
  using Base::options_;
  using Base::restart_identity_;
  using Base::ValidateInitialDensity;
  static constexpr auto dirac_ = physical;
  std::size_t coulomb_staging_cycles_ = 0;
  bool visscher_ = false;
};

// Borrowed electronic columns; the result must outlive this view. Its identity
// fingerprints the actual stored projector representation, not its address.
struct DiracElectronicSpace {
  AOFrame frame;
  BasisDigest hamiltonian, identity;
  NDArray<const std::complex<double>, 2> coefficients;
  std::span<const double> energies, occupations;
  NoPairSpaceView<std::complex<double>> NoPairSpace() const {
    return {frame, {hamiltonian, identity}, coefficients};
  }
};
inline DiracElectronicSpace ElectronicOrbitals(
    const SCFResult<std::complex<double>>& result) {
  ArrayRequire(
      result.Frame().layout == AOFrameLayout::kRkb && result.Channels() == 1,
      ArrayErrorCode::kLayout);
  const auto first = RkbSCFOrbitals::ElectronicFirst(
      result.Energies(), .5 / result.Frame().small_component_scale);
  const auto occupations = result.Occupations();
  for (std::size_t i = 0; i < occupations.size(); ++i) {
    ArrayRequire(occupations[i] == 0 || (i >= first && occupations[i] == 1),
                 ArrayErrorCode::kNumeric);
  }
  const auto full = result.Coefficients();
  const auto n = result.Frame().dimension;
  const NDArray<const std::complex<double>, 2> coefficients(
      full.Storage(), {n, first}, {static_cast<std::ptrdiff_t>(n), 1}, first);
  BasisHash hash;
  hash.Text("autoqc-stored-dirac-electronic-projector-v1");
  for (auto byte : result.Identity()) {
    hash.Byte(byte);
  }
  hash.Word(first);
  for (std::size_t i = 0; i < coefficients.Size(); ++i) {
    const auto value = coefficients.Read(coefficients.LinearOffset(i));
    for (auto component : {value.real(), value.imag()}) {
      ArrayRequire(std::isfinite(component), ArrayErrorCode::kNumeric);
      hash.Word(std::bit_cast<std::uint64_t>(component == 0 ? 0. : component));
    }
  }
  return {result.Frame(),
          result.Identity(),
          hash.Finish(),
          coefficients,
          result.Energies().subspan(first),
          occupations.subspan(first)};
}
DiracElectronicSpace ElectronicOrbitals(
    const SCFResult<std::complex<double>>&&) = delete;

}  // namespace autoqc
#endif
