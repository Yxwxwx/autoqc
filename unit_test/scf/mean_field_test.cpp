#include "scf/mean_field.hpp"

#include <cstddef>
#include <span>

#include "hamiltonian.hpp"
#include "mol/gto_types.hpp"
#include "mol/system.hpp"
#include "scf/jk.hpp"
#include "scf/product.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"
#ifdef AUTOQC_TEST_PRODUCT_GTO
#include "mol/mole_builder.hpp"
#endif

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <numbers>
#include <tuple>

#include <gtest/gtest.h>

namespace autoqc {

template <class Evaluation>
concept HasRealCoulombEvaluation =
    requires(SameSpeciesCoulomb<ElectronSpecies> term,
             std::span<const JKOutput<double>> jk,
             std::span<const NDArray<double, 2>> out) {
      Evaluation::AccumulateInto(term, jk, out);
    };
using RestrictedEvaluation =
    TermEvaluator<SameSpeciesCoulomb<ElectronSpecies>,
                  std::tuple<DeterminantClosure<ClosedShell>>,
                  std::tuple<SpatialAo>>;
using UnrestrictedEvaluation =
    TermEvaluator<SameSpeciesCoulomb<ElectronSpecies>,
                  std::tuple<DeterminantClosure<CollinearUnrestricted>>,
                  std::tuple<SpatialAo>>;
using SpinorEvaluation =
    TermEvaluator<SameSpeciesCoulomb<ElectronSpecies>,
                  std::tuple<DeterminantClosure<GeneralSpinor>>,
                  std::tuple<Spinor2C>>;
static_assert(HasRealCoulombEvaluation<RestrictedEvaluation>);
static_assert(
    !HasRealCoulombEvaluation<TermEvaluator<
        SameSpeciesCoulomb<ElectronSpecies>,
        std::tuple<DeterminantClosure<ClosedShell>>, std::tuple<Spinor2C>>>);
static_assert(!ReferenceTraits<WaveFunction<ProtonSpecies, SlaterDeterminant,
                                            ClosedShell>>::kValid);
static_assert(!TermTraits<SameSpeciesCoulomb<void>>::kValid);

TEST(MeanField,
     PhysicalSpinChannelsAndNativeComplexSpinorsHaveDifferentClosures) {
  std::array<double, 4> ja{1, 2, 3, 4}, jb{2, 3, 4, 5}, ka{3, 4, 5, 6},
      kb{4, 5, 6, 7};
  std::array<double, 4> fa{}, fb{};
  const std::array<JKOutput<double>, 2> jk{
      {{NDArray<double, 2>(ja, {2, 2}), NDArray<double, 2>(ka, {2, 2})},
       {NDArray<double, 2>(jb, {2, 2}), NDArray<double, 2>(kb, {2, 2})}}};
  const std::array out{NDArray<double, 2>(fa, {2, 2}),
                       NDArray<double, 2>(fb, {2, 2})};
  UnrestrictedEvaluation::AccumulateInto(
      SameSpeciesCoulomb<ElectronSpecies>{},
      std::span<const JKOutput<double>>(jk),
      std::span<const NDArray<double, 2>>(out));
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_DOUBLE_EQ(fa[i], ja[i] + jb[i] - ka[i]);
    EXPECT_DOUBLE_EQ(fb[i], ja[i] + jb[i] - kb[i]);
  }
  using T = std::complex<double>;
  std::array<T, 4> j{T{1, 2}, T{3, 4}, T{5, -6}, T{7, -8}},
      k{T{-.5, 1}, 2, 3, 4}, f{};
  const std::array<JKOutput<T>, 1> spinor_jk{
      {{NDArray<T, 2>(j, {2, 2}), NDArray<T, 2>(k, {2, 2})}}};
  const std::array spinor_out{NDArray<T, 2>(f, {2, 2})};
  SpinorEvaluation::AccumulateInto(SameSpeciesCoulomb<ElectronSpecies>{},
                                   std::span<const JKOutput<T>>(spinor_jk),
                                   std::span<const NDArray<T, 2>>(spinor_out));
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(f[i], j[i] - k[i]);
  }
}

using ProductProtonReference =
    WaveFunction<ProtonSpecies, SlaterDeterminant, SpinPolarized>;
static_assert(
    ReferenceTraits<
        ProductReference<RhfWaveFunction, ProductProtonReference>>::kValid);
static_assert(
    ReferenceTraits<
        ProductReference<UhfWaveFunction, ProductProtonReference>>::kValid);
static_assert(!ReferenceTraits<
              ProductReference<RhfWaveFunction, UhfWaveFunction>>::kValid);
static_assert(!ReferenceTraits<ProductReference<
                  ProductProtonReference, ProductProtonReference>>::kValid);
static_assert(
    !ReferenceTraits<ProductReference<int, ProductProtonReference>>::kValid);
static_assert(!ReferenceTraits<ProductReference<
                  ProductReference<RhfWaveFunction, ProductProtonReference>,
                  UhfWaveFunction>>::kValid);
static_assert(
    std::same_as<typename ReferenceTraits<ProductReference<ProductReference<
                     RhfWaveFunction, ProductProtonReference>>>::Closure,
                 typename ReferenceTraits<ProductReference<
                     RhfWaveFunction, ProductProtonReference>>::Closure>);
static_assert(
    TermTraits<CrossSpeciesCoulomb<ElectronSpecies, ProtonSpecies>>::kValid);
static_assert(
    !TermTraits<CrossSpeciesCoulomb<ElectronSpecies, ElectronSpecies>>::kValid);

#ifdef AUTOQC_TEST_PRODUCT_GTO
template <class... S>
concept CanFormPhysicalSystem = requires { typename PhysicalSystem<S...>; };
static_assert(!CanFormPhysicalSystem<SpeciesSpec<ElectronSpecies>,
                                     SpeciesSpec<ElectronSpecies>>);
static_assert(!std::constructible_from<SpeciesDensityView<ProtonSpecies>,
                                       SpeciesSpec<ElectronSpecies>,
                                       NDArray<const double, 2>>);

TEST(MeanField, SpeciesIntegralsMatchIndependentPrimitiveGaussianFormulas) {
  auto ae = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\nEND", "e",
                                   SystemAllocator());
  auto ap = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n2 1\nEND", "p",
                                   SystemAllocator());
  ASSERT_TRUE(ae);
  ASSERT_TRUE(ap);
  const auto me = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Basis(ae.Value().View())
                      .Bohr()
                      .MaxMemory(16)
                      .Build();
  const auto mp = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Basis(ap.Value().View())
                      .Bohr()
                      .MaxMemory(16)
                      .Build();
  const SpeciesSpec<ElectronSpecies> e(me, 2, 1);
  const SpeciesSpec<ProtonSpecies> p(mp, 1, 1836.1526737600675);
  const std::array centers{
      NuclearCenter{{0, 0, 2}, 2, NuclearModel::kPoint, 0}};
  const ClassicalSources sources(centers);
  std::array<double, 1> se{}, he{}, sp{}, hp{}, scratch{}, eri{};
  BudgetAllocator budget(me.GetAllocator(), 16000000);
  Runtime runtime;
  ExecutionContext context(runtime);
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                     AoRepresentation::kSpherical);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  SpeciesOneBodyInto(e, sources, request, {se, {1, 1}}, {he, {1, 1}},
                     {scratch, {1, 1}}, budget.GetAllocator(), context,
                     16000000);
  SpeciesOneBodyInto(p, sources, request, {sp, {1, 1}}, {hp, {1, 1}},
                     {scratch, {1, 1}}, budget.GetAllocator(), context,
                     16000000);
  CrossSpeciesIntegralsInto(e, p, request,
                            NDArray<double, 4>(eri, {1, 1, 1, 1}),
                            budget.GetAllocator(), 16000000);
  EXPECT_NEAR(se[0], 1., 1e-13);
  EXPECT_NEAR(sp[0], 1., 1e-13);
  EXPECT_NEAR(he[0], 1.5 - std::erf(2 * std::sqrt(2.)), 1e-12);
  EXPECT_NEAR(hp[0], 3 / p.Mass() + std::erf(4.), 1e-12);
  EXPECT_NEAR(eri[0], 2 * std::sqrt(4 / (3 * std::numbers::pi)), 1e-12);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
  EXPECT_GT(budget.Stats().peak_bytes, 0U);
  const auto old_s = se, old_h = he;
  EXPECT_THROW(
      SpeciesOneBodyInto(e, sources, request, {se, {1, 1}}, {he, {1, 1}},
                         {scratch, {1, 1}}, budget.GetAllocator(), context, 1),
      ArrayError);
  EXPECT_EQ(se, old_s);
  EXPECT_EQ(he, old_h);
  EXPECT_THROW(SpeciesOneBodyInto(e, sources, request, {se, {1, 1}},
                                  {se, {1, 1}}, {scratch, {1, 1}},
                                  budget.GetAllocator(), context, 16000000),
               ArrayError);
  EXPECT_EQ(se, old_s);
  EXPECT_EQ(he, old_h);
  const auto old_eri = eri;
  EXPECT_THROW(CrossSpeciesIntegralsInto(e, p, request,
                                         NDArray<double, 4>(eri, {1, 1, 1, 1}),
                                         budget.GetAllocator(), 1),
               ArrayError);
  EXPECT_EQ(eri, old_eri);
  context.Close();
  runtime.Shutdown();
}

#endif

}  // namespace autoqc
