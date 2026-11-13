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

}  // namespace autoqc
