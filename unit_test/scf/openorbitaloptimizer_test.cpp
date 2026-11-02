#include "scf/openorbitaloptimizer.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <span>

#include <gtest/gtest.h>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/composition.hpp"
#include "scf/dhf.hpp"
#include "scf/ghf.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/rohf.hpp"
#include "scf/soscf.hpp"
// Supplies the point-group Method binding specialization.
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/point_group.hpp"
#include "wavefunction.hpp"
#if defined(AUTOQC_USE_ZQUATEV)
#include "scf/krhf.hpp"
#endif

namespace autoqc {

template <class Method, class... H>
void CompareOOOForTest(Method& method, const H&... h) {
  SCFOptions controls;
  controls.energy_tolerance = 1e-11;
  controls.gradient_tolerance = controls.density_tolerance = 1e-8;
  method.WithBackend(GtoBackend::kLibcint)
      .WithOptions(controls)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = method.Run(h...);
  ASSERT_TRUE(reference.Report().converged);
  const auto saved = reference.Density().At({0, 0});
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    method.WithJK(algorithm);
    const auto result = method.RunWithOptimizer(
        SCFOpenOrbitalOptimizer(method.Molecule()), h...);
    const auto& report = result.Report();
    EXPECT_TRUE(report.converged);
    EXPECT_GT(report.ooo_calls, 0U);
    EXPECT_GT(report.ooo_fock_calls, 1U);
    EXPECT_GT(report.ooo_steps, 0U);
    EXPECT_NEAR(report.energy, reference.Report().energy, 1e-8);
    EXPECT_LT(report.gradient_norm, 1e-7);
    EXPECT_LT(report.orthogonality_error, 1e-9);
    EXPECT_NEAR(report.electrons, method.Molecule().View().electrons, 1e-8);
    EXPECT_EQ(result.Identity(), reference.Identity());
    EXPECT_EQ(reference.Density().At({0, 0}), saved);
    EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
              result.Density().StorageBegin());
    EXPECT_EQ(report.newton_hessian_calls, 0U);
    msg::println(
        "OOO E={:.14f} calls={} Fock={} steps={} fallback={} backend={}",
        report.energy, report.ooo_calls, report.ooo_fock_calls,
        report.ooo_steps, report.ooo_fallbacks, report.ooo_backend_converged);
  }
}
TEST(OpenOrbitalOptimizer, PhysicalMethodsIncoreAndDirect) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Atom("H", .8, .1, .2)
                       .Charge(1)
                       .Basis("sto-3g", 0)
                       .MaxMemory(128)
                       .Build();
  RHF rhf(mol);
  CompareOOOForTest(rhf);
  UHF uhf(mol);
  CompareOOOForTest(uhf);
  GHF ghf(mol);
  CompareOOOForTest(ghf);
  X2CHF two(mol);
  CompareOOOForTest(two, X2C1e<X2COneBodyOptions{.uncontract = false}>{});
  DHF<> dc(mol);
  CompareOOOForTest(dc);
  DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}> gaunt(mol);
  CompareOOOForTest(gaunt);
  DHF<DiracOptions{.interaction = DiracInteraction::kBreit}> breit(mol);
  CompareOOOForTest(breit);
}
TEST(OpenOrbitalOptimizer, OpenShellEmptyBetaAndWater) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g", 0)
                         .MaxMemory(128)
                         .Build();
  RHF rhf(water);
  CompareOOOForTest(rhf);
  const auto li = Mole::Create()
                      .Atom("Li", 0, 0, 0)
                      .Atom("H", 0, 0, 1.5)
                      .Charge(1)
                      .Basis("sto-3g", 0)
                      .MaxMemory(128)
                      .Build();
  UHF uhf(li);
  uhf.WithSpin(1);
  CompareOOOForTest(uhf);
  const auto h3 = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Atom("H", 0, 0, .74)
                      .Atom("H", .8, .1, .2)
                      .Charge(2)
                      .Basis("sto-3g", 0)
                      .MaxMemory(128)
                      .Build();
  UHF polarized(li);
  polarized.WithSpin(3);
  CompareOOOForTest(polarized);
  // One electron has no alpha self-interaction: core is already stationary.
  UHF one(h3);
  one.WithBackend(GtoBackend::kLibcint)
      .WithSpin(1)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto analytic = one.Run();
  const auto skipped = one.RunWithOptimizer(SCFOpenOrbitalOptimizer(h3));
  EXPECT_TRUE(skipped.Report().converged);
  EXPECT_EQ(skipped.Report().ooo_calls, 0U);
  EXPECT_NEAR(skipped.Report().energy, analytic.Report().energy, 1e-10);
}
TEST(OpenOrbitalOptimizer, BudgetsCapabilitiesAndLatestOwnership) {
  static_assert(OpenOrbitalOptimizerCapabilities().complex);
  static_assert(!OpenOrbitalOptimizerCapabilities().shared_spin_orbitals);
  static_assert(!OpenOrbitalOptimizerCapabilities().kramers_chart);
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, -.757, .587)
                       .Atom("H", 0, .757, .587)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  RHF method(mol);
  method.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = method.Run();
  SCFOpenOrbitalOptimizerOptions options;
  options.max_fock_calls = 1;
  const auto fallback =
      method.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol, options));
  EXPECT_TRUE(fallback.Report().converged);
  EXPECT_EQ(fallback.Report().ooo_calls, 1U);
  EXPECT_EQ(fallback.Report().ooo_fock_calls, 1U);
  EXPECT_GT(fallback.Report().ooo_fallbacks, 0U);
  EXPECT_NEAR(fallback.Report().energy, reference.Report().energy, 1e-9);
  const auto latest = method.LatestResult();
  options = {};
  options.external_reserve_bytes = mol.MaxMemoryBytes();
  EXPECT_THROW(method.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol, options)),
               ArrayError);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            latest.Density().StorageBegin());
  options = {};
  options.max_iterations = std::numeric_limits<int>::max();
  EXPECT_THROW((SCFOpenOrbitalOptimizer(mol, options)), ArrayError);
  ROHF shared(mol);
  shared.WithBackend(GtoBackend::kLibcint);
  EXPECT_THROW(shared.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol)),
               ArrayError);
#if defined(AUTOQC_USE_ZQUATEV)
  KRHF kr(mol);
  kr.WithBackend(GtoBackend::kLibcint);
  EXPECT_THROW(
      kr.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol),
                          X2C1e<X2COneBodyOptions{.uncontract = false}>{}),
      ArrayError);
#endif
#if defined(_OPENMP)
  bool rejected = false;
#pragma omp parallel num_threads(1) shared(rejected)
  {
    try {
      (void)method.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol));
    } catch (const ArrayError&) {
      rejected = true;
    }
  }
  EXPECT_TRUE(rejected);
#endif
  const auto he = Mole::Create()
                      .Atom("He", 0, 0, 0)
                      .Basis("sto-3g", 0)
                      .MaxMemory(32)
                      .Build();
  RHF closed(he);
  closed.WithBackend(GtoBackend::kLibcint);
  const auto empty = closed.RunWithOptimizer(SCFOpenOrbitalOptimizer(he));
  EXPECT_TRUE(empty.Report().converged);
  EXPECT_EQ(empty.Report().ooo_calls, 0U);
}
TEST(OpenOrbitalOptimizer, CallbacksRestoreAndControlledWorkspaceReplay) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  RHF method(mol);
  method.WithBackend(GtoBackend::kLibcint);
  const auto reference = method.Run();
  method.WithResponse(reference, [&](auto&& potential, std::size_t) {
    BudgetAllocator tracked(mol.GetAllocator());
    std::array<double, 12> data{};
    std::array<double, 2> eps{}, occ{2, 0};
    std::array<double, 4> effective{};
    const SCFStateView<double> state{reference.Frame(),
                                     1,
                                     std::span(data).first(4),
                                     std::span(data).subspan(4, 4),
                                     std::span(data).subspan(8, 4),
                                     eps,
                                     occ};
    SCFOrbitalChart chart(NDArray<const double, 2>(occ, {1, 2}),
                          tracked.GetAllocator());
    const std::array<double, 1> displacement{.2};
    chart.RotateInto(reference.Coefficients(),
                     NDArray<const double, 1>(displacement, {1}),
                     state.Coefficients(0));
    const auto density = [&](std::size_t) {
      for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
          state.Density(0).At({i, j}) = 2 * state.Coefficients(0).At({i, 0}) *
                                        state.Coefficients(0).At({j, 0});
        }
      }
    };
    const auto build = [&](auto current, std::span<double> out) {
      potential(current.frame,
                NDArray<const double, 3>(current.density, {1, 2, 2}),
                NDArray<double, 3>(current.fock, {1, 2, 2}));
      CopyInto(reference.Hcore(), current.Fock(0), 1., 1.);
      std::ranges::copy(current.fock, out.begin());
    };
    density(0);
    build(state, effective);
    const SCFProblemView<double> problem{reference.Frame(), reference.Overlap(),
                                         reference.Hcore(),
                                         NuclearRepulsion(mol.View())};
    const auto energy = [&] { return SCFEnergy(problem, state); };
    const auto initial_energy = energy();
    const auto saved = data;
    const auto saved_effective = effective;
    const auto before = tracked.Stats().live_bytes;
    SCFOpenOrbitalOptimizerWorkspace<double> work(
        state.frame, reference.Identity(), 2, 1,
        [&](std::size_t, std::size_t i) { return occ[i]; }, method,
        tracked.GetAllocator());
    EXPECT_EQ(work.ControlledBytes(),
              sizeof(work) + tracked.Stats().live_bytes - before);
    EXPECT_EQ(work.Bytes(), work.ControlledBytes() + work.ExternalBytes());
    work.Validate(problem, state, method, SCFOptions{});
    struct RestrictedPairs : SCFIndependentOrbitals {
      static bool SOSCFPair(std::size_t, std::size_t, std::size_t) {
        return false;
      }
    };
    {
      RestrictedPairs restricted;
      SCFOpenOrbitalOptimizerWorkspace<double> constrained(
          state.frame, reference.Identity(), 2, 1,
          [&](std::size_t, std::size_t i) { return occ[i]; }, restricted,
          tracked.GetAllocator());
      EXPECT_THROW(
          constrained.Validate(problem, state, restricted, SCFOptions{}),
          ArrayError);
      EXPECT_EQ(data, saved);
    }
    const auto allocations = tracked.Stats().allocations;
    SCFReport calibrated;
    calibrated.energy = initial_energy;
    calibrated.gradient_norm = 1;
    const bool calibrated_step =
        work.TryStep(state, std::span(effective), 2, method, build, density,
                     energy, calibrated, 1e-8, potential);
    EXPECT_TRUE(calibrated_step);
    ArrayRequire(calibrated_step, ArrayErrorCode::kBackend);
    const auto final_call = calibrated.ooo_fock_calls;
    EXPECT_GT(final_call, 1U);
    ArrayRequire(final_call > 1, ArrayErrorCode::kBackend);
    data = saved;
    effective = saved_effective;
    for (int stage = 0; stage < 6; ++stage) {
      const int failure_kind = stage % 3;
      const auto target = stage < 3 ? 1U : final_call;
      std::array<std::size_t, 3> calls{};
      work.Reset();
      SCFReport report;
      report.energy = initial_energy;
      report.gradient_norm = 1;
      EXPECT_THROW(
          work.TryStep(
              state, std::span(effective), 2, method,
              [&](auto current, std::span<double> out) {
                build(current, out);
                ++calls[1];
                if (failure_kind == 1 && calls[1] == target) {
                  throw 42;
                }
              },
              [&](std::size_t h) {
                density(h);
                ++calls[0];
                if (failure_kind == 0 && calls[0] == target) {
                  throw 42;
                }
              },
              [&] {
                ++calls[2];
                if (failure_kind == 2 && calls[2] == target) {
                  throw 42;
                }
                return energy();
              },
              report, 1e-8,
              [&](auto frame, auto d, auto f) { potential(frame, d, f); }),
          int);
      EXPECT_EQ(data, saved);
      EXPECT_EQ(effective, saved_effective);
      EXPECT_EQ(report.ooo_steps, 0U);
      EXPECT_EQ(tracked.Stats().allocations, allocations);
    }
    work.Reset();
    SCFReport report;
    report.energy = initial_energy;
    report.gradient_norm = 1;
    EXPECT_THROW(work.TryStep(state, state.fock, 2, method, build, density,
                              energy, report, 1e-8, potential),
                 ArrayError);
    EXPECT_EQ(data, saved);
    EXPECT_EQ(report.ooo_calls, 0U);
    for (int repeat = 0; repeat < 2; ++repeat) {
      work.Reset();
      data = saved;
      effective = saved_effective;
      report = {};
      report.energy = initial_energy;
      report.gradient_norm = 1;
      EXPECT_TRUE(work.TryStep(state, std::span(effective), 2, method, build,
                               density, energy, report, 1e-8, potential));
      EXPECT_GT(report.ooo_steps, 0U);
      EXPECT_LT(energy(), initial_energy);
      EXPECT_NEAR(energy(), reference.Report().energy, 1e-10);
      EXPECT_EQ(tracked.Stats().allocations, allocations);
    }
    return 0;
  });
}

TEST(OpenOrbitalOptimizer,
     HamiltonianBindingsUsePhysicalModelsAndPreserveCapabilities) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Charge(1)
                       .Basis("sto-3g", 1)
                       .MaxMemory(128)
                       .Build();
  const auto check = [&]<class Backend>(auto h) {
    Backend backend(mol);
    SCFOptions controls;
    controls.energy_tolerance = 1e-12;
    controls.gradient_tolerance = controls.density_tolerance = 1e-9;
    backend.WithOptions(controls).WithInitialGuess(InitialGuessKind::kCore);
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      backend.WithJK(algorithm);
      const auto result = bound.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol));
      ASSERT_TRUE(result.Report().converged);
      EXPECT_GT(result.Report().ooo_calls, 0U);
      EXPECT_GT(result.Report().ooo_steps, 0U);
      EXPECT_EQ(result.Identity(), reference.Identity());
      EXPECT_EQ(result.Frame(), reference.Frame());
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
      EXPECT_LT(result.Report().gradient_norm, 1e-7);
      EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
                result.Density().StorageBegin());
    }
    const auto retained = backend.LatestResult();
    const auto other = Mole::Create()
                           .Atom("He", 0, 0, 0)
                           .Atom("H", 0, 0, 1.4)
                           .Bohr()
                           .Charge(1)
                           .Basis("sto-3g", 1)
                           .MaxMemory(128)
                           .Build();
    const auto available = mol.ResourceOwner()->AvailableBytes();
    EXPECT_THROW(bound.RunWithOptimizer(SCFOpenOrbitalOptimizer(other)),
                 ArrayError);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
              retained.Density().StorageBegin());
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  };
  const auto nr =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{.7},
                  SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
  check.template operator()<RHF>(nr);
  check.template operator()<ComplexRHF>(nr);
  check.template operator()<UHF>(nr);

  check.template operator()<GHF>(nr);
  const auto two = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<X2COneBodyOptions{.uncontract = false}>>{
          .7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
  check.template operator()<X2CHF>(two);

  const auto four = [&]<DiracInteraction interaction>() {
    constexpr DiracOptions physical{.interaction = interaction};
    const auto h = [&] {
      const OneBody<ElectronSpecies, DiracModel<>> core{.7};
      const SameSpeciesCoulomb<ElectronSpecies> coulomb{.8};
      if constexpr (interaction == DiracInteraction::kCoulomb) {
        return Hamiltonian{core, coulomb, ScalarEnergy{.125}};
      } else if constexpr (interaction == DiracInteraction::kGaunt) {
        return Hamiltonian{core, coulomb, GauntInteraction{.35},
                           ScalarEnergy{.125}};
      } else {
        return Hamiltonian{core, coulomb, BreitInteraction{.35},
                           ScalarEnergy{.125}};
      }
    }();
    check.template operator()<DHF<physical>>(h);
  };
  four.template operator()<DiracInteraction::kCoulomb>();
  four.template operator()<DiracInteraction::kGaunt>();
  four.template operator()<DiracInteraction::kBreit>();
  ROHF shared(mol);
  const auto shared_bound =
      Method<decltype(nr), RohfWaveFunction>::Bind(nr, shared);
  EXPECT_THROW(shared_bound.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol)),
               ArrayError);
#ifdef AUTOQC_USE_ZQUATEV
  KRHF paired(mol);
  const auto paired_bound =
      Method<decltype(two), KrWaveFunction>::Bind(two, paired);
  EXPECT_THROW(paired_bound.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol)),
               ArrayError);
#endif
}

}  // namespace autoqc

#if defined(AUTOQC_USE_ZQUATEV)
namespace autoqc {
TEST(OpenOrbitalOptimizer, DoubleGroupRejectsUnconstrainedForeignRotations) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.7)
                       .Atom("H", 0, 0, .7)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  const Hamiltonian h{OneBody<ElectronSpecies, X2C1e<>>{},
                      SameSpeciesCoulomb<ElectronSpecies>{},
                      ClampedNucleiEnergy{}};
  X2CHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  const auto check = [&]<class TR>() {
    using S = SymmetrySpec<DoublePointGroupTable<PointGroup::kC2v>,
                           NoSpinRestriction, TR>;
    const auto bound =
        Method<decltype(h), GhfWaveFunction, S>::Bind(h, backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    const auto available = mol.ResourceOwner()->AvailableBytes();
    EXPECT_THROW(bound.RunWithOptimizer(SCFOpenOrbitalOptimizer(mol)),
                 ArrayError);
    EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
              reference.Density().StorageBegin());
    EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), available);
  };
  check.template operator()<NoTimeReversalReduction>();
  check.template operator()<RequireTimeReversal>();
}
}  // namespace autoqc
#endif
