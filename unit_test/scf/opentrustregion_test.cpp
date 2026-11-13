#include "scf/opentrustregion.hpp"

#include <opentrustregion.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "scf/composition.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/dirac_composition.hpp"
#include "scf/driver.hpp"
#include "scf/ghf.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/mean_field.hpp"
#include "scf/newton.hpp"
#include "scf/response.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/rohf.hpp"
#include "scf/soscf.hpp"
#include "scf/symmetry_orbitals.hpp"
// Supplies the point-group Method binding specialization.
#include "scf/symmetry.hpp"  // IWYU pragma: keep
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/allocator.hpp"
#include "utils/double_group.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/point_group.hpp"
#include "utils/solver.hpp"
#include "wavefunction.hpp"
#if defined(AUTOQC_USE_ZQUATEV)
#include "scf/krhf.hpp"
#endif

namespace autoqc {

template <class Method, class T>
concept CanAnalyzeOTRForTest =
    requires(const Method& method, const SCFResult<T>& result) {
      AnalyzeOpenTrustRegionStability(method, result);
    };
using OTRCompositionH =
    Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>,
                SameSpeciesCoulomb<ElectronSpecies>>;
using OTRCompositionBinding =
    decltype(Method<const OTRCompositionH, RhfWaveFunction>::Bind(
        std::declval<const OTRCompositionH&>(), std::declval<RHF&>()));
static_assert(CanAnalyzeOTRForTest<RHF, double>);
static_assert(!CanAnalyzeOTRForTest<RHF, std::complex<double>>);
static_assert(CanAnalyzeOTRForTest<OTRCompositionBinding, double>);
static_assert(
    !CanAnalyzeOTRForTest<OTRCompositionBinding, std::complex<double>>);

template <class Method, class... H>
SCFOpenTrustRegionReport CompareOTRForTest(Method& method,
                                           SCFOpenTrustRegionOptions options,
                                           const H&... h) {
  SCFOptions controls;
  controls.energy_tolerance = 1e-12;
  controls.gradient_tolerance = controls.density_tolerance = 1e-10;
  method.WithBackend(GtoBackend::kLibcint)
      .WithOptions(controls)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto result = method.Run(h...);
  EXPECT_TRUE(result.Report().converged);
  auto native = options.PhysicalOptions();
  native.eigen.tolerance.absolute = 1e-9;
  native.eigen.tolerance.relative = 0;
  const auto reference = AnalyzeStability(method, result, native, h...);
  const auto value =
      AnalyzeOpenTrustRegionStability(method, result, options, h...);
  EXPECT_EQ(value.backend_info, 0);
  EXPECT_TRUE(value.stability.mode_valid);
  EXPECT_NEAR(value.stability.root.value, reference.root.value, 1e-7);
  EXPECT_EQ(value.stability.status, reference.status);
  EXPECT_EQ(value.stability.domain.response, reference.domain.response);
  EXPECT_EQ(value.stability.domain.orbitals, reference.domain.orbitals);
  EXPECT_EQ(value.stability.domain.stationarity, reference.domain.stationarity);
  EXPECT_EQ(value.stability.domain.real_coordinates,
            reference.domain.real_coordinates);
  EXPECT_EQ(value.stability.domain.allow_spin_breaking,
            reference.domain.allow_spin_breaking);
  EXPECT_EQ(value.stability.domain.allow_time_reversal_breaking,
            reference.domain.allow_time_reversal_breaking);
  EXPECT_TRUE(value.stability.domain.constraints_verified);
  EXPECT_LE(value.stability.root.residual, options.residual_tolerance);
  EXPECT_EQ(value.hessian_calls, value.backend_hessian_calls + 1);
  EXPECT_EQ(method.LatestResult().Identity(), result.Identity());
  EXPECT_EQ(method.LatestResult().Report().energy, result.Report().energy);
  return value;
}

TEST(OpenTrustRegion, PhysicalMethodsAndDiracInteractions) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  RHF rhf(mol);
  CompareOTRForTest(rhf, {});
  UHF uhf(mol);
  CompareOTRForTest(uhf, {});
  ROHF rohf(mol);
  CompareOTRForTest(rohf, {});
  GHF ghf(mol);
  CompareOTRForTest(ghf, {});
  X2CHF two(mol);
  CompareOTRForTest(two, {}, X2C1e<X2COneBodyOptions{.uncontract = false}>{});
  DHF<> four(mol);
  CompareOTRForTest(four, {});
  DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}> gaunt(mol);
  CompareOTRForTest(gaunt, {});
  DHF<DiracOptions{.interaction = DiracInteraction::kBreit}> breit(mol);
  CompareOTRForTest(breit, {});
#if defined(AUTOQC_USE_ZQUATEV)
  KRHF kr(mol);
  CompareOTRForTest(kr, {}, X2C1e<X2COneBodyOptions{.uncontract = false}>{});
  CompareOTRForTest(kr, {}, DiracHamiltonian<>{});
#endif
}

TEST(OpenTrustRegion, OpenShellOccupiedSpaces) {
  const auto mol = Mole::Create()
                       .Atom("Li", 0, 0, 0)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  UHF uhf(mol);
  uhf.WithSpin(1);
  CompareOTRForTest(uhf, {});
  ROHF rohf(mol);
  rohf.WithSpin(1);
  CompareOTRForTest(rohf, {});
}

static_assert(OpenTrustRegionCapabilities().lowest_roots == 1);
static_assert(OpenTrustRegionCapabilities().orbital_optimization);
static_assert(!OpenTrustRegionCapabilities().concurrent_calls);

}  // namespace autoqc

#if defined(AUTOQC_USE_ZQUATEV)
namespace autoqc {
using OTRGroupH =
    Hamiltonian<OneBody<ElectronSpecies, X2C1e<>>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;
template <PointGroup group, class TR = NoTimeReversalReduction>
using OTRGroupS =
    SymmetrySpec<DoublePointGroupTable<group>, NoSpinRestriction, TR>;

}  // namespace autoqc

namespace autoqc {}  // namespace autoqc

#endif
