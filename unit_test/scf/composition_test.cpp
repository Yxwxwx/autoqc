#include "scf/composition.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <utility>

#include <gtest/gtest.h>

#include "hamiltonian.hpp"
#include "method.hpp"
#include "mol/basis.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/ghf.hpp"
#include "scf/iteration.hpp"
#include "scf/rhf.hpp"
#include "scf/rohf.hpp"
#include "scf/uhf.hpp"
#include "spaces.hpp"
#include "wavefunction.hpp"

namespace autoqc {

template <class T>
concept AcceptsTemporarySCFModel = requires {
  SCFSourceModel(std::declval<T>());
  SCFTargetModel(std::declval<T>());
};
static_assert(!AcceptsTemporarySCFModel<NonrelativisticOneBody>);
static_assert(!AcceptsTemporarySCFModel<const NonrelativisticOneBody>);
template <class T>
concept RejectsExplicitTemporarySCFModel = !requires {
  SCFSourceModel<const T>(std::declval<T>());
} && !requires { SCFTargetModel<const T>(std::declval<T>()); };
static_assert(RejectsExplicitTemporarySCFModel<NonrelativisticOneBody>);
static_assert(RejectsExplicitTemporarySCFModel<const NonrelativisticOneBody>);
static_assert(
    RejectsExplicitTemporarySCFModel<
        SCFReferenceModels<NonrelativisticOneBody, NonrelativisticOneBody>>);

static_assert(
    AcceptsTemporarySCFModel<
        SCFReferenceModels<NonrelativisticOneBody, NonrelativisticOneBody>>);

using CompositionH = Hamiltonian<OneBody<ElectronSpecies, NonrelativisticModel>,
                                 SameSpeciesCoulomb<ElectronSpecies>,
                                 ClampedNucleiEnergy, ScalarEnergy>;

template <class S, class R, class T>
concept CanFormCompositionSpace = requires { typename AoSpace<S, R, T>; };

TEST(Composition, BorrowedModelsPreserveSourceAndTargetLifetimes) {
  const NonrelativisticOneBody source, target;
  EXPECT_EQ(&SCFSourceModel(source), &source);
  EXPECT_EQ(&SCFTargetModel(target), &target);
  const auto& from = SCFSourceModel(SCFReferenceModels(source, target));
  const auto& to = SCFTargetModel(SCFReferenceModels(source, target));
  EXPECT_EQ(&from, &source);
  EXPECT_EQ(&to, &target);
}

TEST(Composition, NoSymmetryMatchesNativeMethodsAndOwnsReturnedResult) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .BasisFile(AUTOQC_TEST_BASIS_DIR "/sto-3g.1.nw")
                       .Build();
  const CompositionH h{};
  const auto check = [&]<class Backend>() {
    Backend backend(mol);
    backend.WithBackend(GtoBackend::kLibcint);
    const auto before = backend.Run();
    const auto bound =
        Method<const CompositionH, typename Backend::WaveFunctionType>::Bind(
            h, backend);
    const auto after = bound.Run();
    ASSERT_TRUE(after.Report().converged);
    EXPECT_NEAR(after.Report().energy, before.Report().energy, 1e-12);
    EXPECT_NEAR(after.Report().electrons, 2., 1e-12);
    EXPECT_LT(after.Report().gradient_norm, 1e-8);
    EXPECT_NE(after.Identity(), before.Identity());
  };
  check.template operator()<RHF>();
  check.template operator()<ComplexRHF>();
  check.template operator()<UHF>();
  check.template operator()<ROHF>();
  check.template operator()<GHF>();
  const auto result = [&] {
    RHF backend(mol);
    CompositionH local{};
    return Method<CompositionH, RhfWaveFunction>::Bind(local, backend).Run();
  }();
  EXPECT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().energy, -1.1167143251757512, 1e-10);
}

TEST(Composition, TypedSpacesKeepActualFramesAndRejectIncompatibleSectors) {
  using C = std::complex<double>;
  using Spatial = AoSpace<ElectronSpecies, SpatialAo, double>;
  using Complex = AoSpace<ElectronSpecies, SpatialAo, C>;
  using Native = AoSpace<ElectronSpecies, Spinor2C, C>;
  using Four = AoSpace<ElectronSpecies, Rkb4C, C>;
  using Proton = AoSpace<ProtonSpecies, SpatialAo, double>;
  using ProtonReference =
      WaveFunction<ProtonSpecies, SlaterDeterminant, SpinPolarized>;
  struct BadScalarBackend {
    using WaveFunctionType = GhfWaveFunction;
    using CoulombRepresentation = Spinor2C;
    using Scalar = double;
  };
  static_assert(!ElectronicCompositionCompatible<
                GhfWaveFunction, BadScalarBackend,
                OneBody<ElectronSpecies, NonrelativisticModel>>());
  static_assert(SpaceTraits<Spatial>::kValid && SpaceTraits<Proton>::kValid);
  static_assert(!SpaceTraits<int>::kValid);
  static_assert(!CanFormCompositionSpace<ElectronSpecies, Spinor2C, double>);
  static_assert(!CanFormCompositionSpace<ElectronSpecies, Rkb4C, double>);
  static_assert(LocalSectorCompatible<RhfWaveFunction, Spatial>() &&
                LocalSectorCompatible<RhfWaveFunction, Complex>() &&
                LocalSectorCompatible<GhfWaveFunction, Complex>() &&
                LocalSectorCompatible<GhfWaveFunction, Native>() &&
                LocalSectorCompatible<KrWaveFunction, Four>() &&
                LocalSectorCompatible<ProtonReference, Proton>());
  static_assert(!LocalSectorCompatible<RhfWaveFunction, Native>() &&
                !LocalSectorCompatible<GhfWaveFunction, Spatial>() &&
                !LocalSectorCompatible<KrWaveFunction, Complex>() &&
                !LocalSectorCompatible<RhfWaveFunction, Proton>() &&
                !LocalSectorCompatible<ProtonReference, Spatial>());
  const auto mol =
      Mole::Create().Atom("O", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto spatial = Spatial::FromMolecule(mol.View());
  const auto native = Native::FromMolecule(mol.View());
  const auto four =
      Four::FromMolecule(mol.View(), AoRepresentation::kSpinor, 1. / 182);
  EXPECT_EQ(spatial.Frame(),
            MakeAOFrame(mol.View(), AoRepresentation::kSpherical));
  EXPECT_EQ(native.Frame(), MakeAOFrame(mol.View(), AoRepresentation::kSpinor));
  EXPECT_EQ(four.Frame(), MakeAOFrame(mol.View(), AoRepresentation::kSpinor,
                                      AOFrameLayout::kRkb, 1. / 182));
  EXPECT_EQ(native.Frame().dimension, 2 * spatial.Frame().dimension);
  EXPECT_EQ(four.Frame().dimension, 2 * native.Frame().dimension);
  EXPECT_NO_THROW(spatial.Validate(mol.View()));
  EXPECT_NO_THROW(four.Validate(mol.View()));
  auto wrong = spatial.Frame();
  wrong.identity[0] ^= 1;
  EXPECT_THROW(Spatial(wrong).Validate(mol.View()), ArrayError);
  EXPECT_THROW((Native(four.Frame())), ArrayError);
  EXPECT_THROW((Four(native.Frame())), ArrayError);
  wrong = native.Frame();
  ++wrong.dimension;
  EXPECT_THROW((Native(wrong)), ArrayError);
  wrong = four.Frame();
  wrong.small_component_scale = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((Four(wrong)), ArrayError);
}

}  // namespace autoqc
