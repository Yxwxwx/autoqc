#include "scf/mean_field.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

#include "hamiltonian.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/system.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/product.hpp"
#include "scf/reference.hpp"
#include "spaces.hpp"
#include "utils/blas.hpp"
#include "utils/einsum.hpp"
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
#include <limits>
#include <numbers>
#include <optional>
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

TEST(MeanField, SharedSCFCyclesRequireASecondFreshCandidate) {
  SCFOptions options;
  options.max_cycles = 8;
  std::size_t evaluations = 0, advances = 0;
  const auto evaluate = [&](std::size_t cycle, SCFReport& report) {
    ++evaluations;
    report.energy = report.variational_energy = -1;
    report.gradient_norm = cycle == 2 ? .1 : 0;
    report.density_change = report.orthogonality_error = 0;
  };
  const auto advance = [&](std::size_t, bool, double, SCFReport&) {
    ++advances;
  };
  const auto valid = [](const SCFReport&) { return true; };
  const auto report = RunSCFCycles(options, {}, evaluate, advance, valid);
  EXPECT_TRUE(report.converged);
  EXPECT_EQ(report.iterations, 4U);
  EXPECT_EQ(evaluations, 5U);
  EXPECT_EQ(advances, 4U);
  options.max_cycles = 2;
  SCFReport old;
  old.converged = true;
  EXPECT_FALSE(RunSCFCycles(options, old, evaluate, advance, valid).converged);
  options.max_cycles = 5;
  EXPECT_FALSE(
      RunSCFCycles(options, {}, evaluate, advance, [](const SCFReport&) {
        return false;
      }).converged);
  EXPECT_THROW(RunSCFCycles(
                   options, {},
                   [](std::size_t, SCFReport& r) {
                     r.energy = std::numeric_limits<double>::quiet_NaN();
                   },
                   advance, valid),
               ArrayError);
}

TEST(MeanField, SpatialSpinorClosureRetainsAllExchangeBlocks) {
  using T = std::complex<double>;
  using Evaluation =
      TermEvaluator<SameSpeciesCoulomb<ElectronSpecies>,
                    std::tuple<DeterminantClosure<GeneralSpinor>>,
                    std::tuple<SpatialAo>>;
  static_assert(Evaluation::kChannels == 1 && Evaluation::kJKChannels == 4);
  std::array<T, 4> ja{1, 2, 3, 4}, jb{5, 6, 7, 8};
  std::array<T, 16> exchange{}, f{};
  for (std::size_t i = 0; i < 16; ++i) {
    exchange[i] = {.1 * static_cast<double>(i),
                   -.2 * static_cast<double>(i + 1)};
  }
  std::array<JKOutput<T>, 4> jk{};
  for (std::size_t i = 0; i < 4; ++i) {
    jk[i].k = NDArray<T, 2>(std::span(exchange).subspan(4 * i, 4), {2, 2});
  }
  jk[0].j = NDArray<T, 2>(ja, {2, 2});
  jk[3].j = NDArray<T, 2>(jb, {2, 2});
  // Off-diagonal J is absent: it is not part of charge density.
  const std::array out{NDArray<T, 2>(f, {4, 4})};
  Evaluation::AccumulateInto(SameSpeciesCoulomb<ElectronSpecies>{.7},
                             std::span<const JKOutput<T>>(jk),
                             std::span<const NDArray<T, 2>>(out));
  for (std::size_t p = 0; p < 4; ++p) {
    for (std::size_t q = 0; q < 4; ++q) {
      const auto a = p / 2, b = q / 2, index = (p % 2) * 2 + q % 2;
      const auto expected = (a == b ? .7 * ja[index] + .7 * jb[index] : T{}) -
                            .7 * exchange[(2 * a + b) * 4 + index];
      EXPECT_NEAR(std::abs(f[p * 4 + q] - expected), 0, 1e-15);
    }
  }
  const auto saved = f;
  jk[2].k = NDArray<T, 2>(std::span(exchange).first(3), {1, 3});
  EXPECT_THROW(
      Evaluation::AccumulateInto(SameSpeciesCoulomb<ElectronSpecies>{1},
                                 std::span<const JKOutput<T>>(jk),
                                 std::span<const NDArray<T, 2>>(out)),
      ArrayError);
  EXPECT_EQ(f, saved);
}

TEST(MeanField, AssembledRkbClosureAppliesNoAdditionalOperatorFactors) {
  using T = std::complex<double>;
  std::array<T, 16> j{}, k{}, f{};
  for (std::size_t i = 0; i < 16; ++i) {
    j[i] = {.1 * static_cast<double>(i), .03};
    k[i] = {.2, -.05 * static_cast<double>(i)};
  }
  const std::array<JKOutput<T>, 1> jk{
      {{NDArray<T, 2>(j, {4, 4}), NDArray<T, 2>(k, {4, 4})}}};
  const std::array out{NDArray<T, 2>(f, {4, 4})};
  DeterminantJKClosure<GeneralSpinor, Rkb4C>::AccumulateInto(
      1., std::span<const JKOutput<T>>(jk),
      std::span<const NDArray<T, 2>>(out));
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_EQ(f[i], j[i] - k[i]);
  }
}

TEST(MeanField, RepeatedTermsAccumulateTheirCompletePhysicalScales) {
  std::array<double, 4> j{1, 2, 3, 4}, k{5, 6, 7, 8}, f{9, 10, 11, 12};
  const auto before = f;
  const std::array<JKOutput<double>, 1> jk{
      {{NDArray<double, 2>(j, {2, 2}), NDArray<double, 2>(k, {2, 2})}}};
  const std::array out{NDArray<double, 2>(f, {2, 2})};
  const Hamiltonian h{SameSpeciesCoulomb<ElectronSpecies>{.75},
                      SameSpeciesCoulomb<ElectronSpecies>{-.25}};
  h.Visit([&](const auto& term) {
    RestrictedEvaluation::AccumulateInto(
        term, std::span<const JKOutput<double>>(jk),
        std::span<const NDArray<double, 2>>(out));
  });
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_DOUBLE_EQ(f[i], before[i] + .5 * (j[i] - .5 * k[i]));
  }
}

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

TEST(MeanField, PreflightErrorsLeaveAllOutputChannelsUntouched) {
  std::array<double, 4> j{}, k{}, f{9, 9, 9, 9};
  const std::array<JKOutput<double>, 1> jk{
      {{NDArray<double, 2>(j, {2, 2}), NDArray<double, 2>(k, {2, 2})}}};
  const std::array out{NDArray<double, 2>(f, {2, 2})};
  const auto call = [&](double scale, auto outputs) {
    RestrictedEvaluation::AccumulateInto(
        SameSpeciesCoulomb<ElectronSpecies>{scale},
        std::span<const JKOutput<double>>(jk), outputs);
  };
  EXPECT_THROW(call(std::numeric_limits<double>::infinity(),
                    std::span<const NDArray<double, 2>>(out)),
               ArrayError);
  EXPECT_EQ(f, (std::array<double, 4>{9, 9, 9, 9}));
  const std::array alias{NDArray<double, 2>(j, {2, 2})};
  EXPECT_THROW(call(1, std::span<const NDArray<double, 2>>(alias)), ArrayError);
  EXPECT_EQ(j, (std::array<double, 4>{}));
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

TEST(MeanField, ProductFunctionalAndJointCyclesUseTheExistingPhysicalKernels) {
  using W = ProductReference<RhfWaveFunction, ProductProtonReference>;
  static_assert(SpatialMatterProductCompatible<W>());
  static_assert(SpatialMatterProductCompatible<
                ProductReference<ProductProtonReference, UhfWaveFunction>>());
  static_assert(!SpatialMatterProductCompatible<RhfWaveFunction>());
  auto basis = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\nEND",
                                      "product", SystemAllocator());
  ASSERT_TRUE(basis);
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Bohr()
                       .Basis(basis.Value().View())
                       .MaxMemory(16)
                       .Build();
  const SpeciesSpec<ElectronSpecies> e(mol, 2, 1);
  const SpeciesSpec<ProtonSpecies> p(mol, 1, 1836.1526737600675);
  const std::array<double, 1> se{1}, sp{1}, he{-1.5}, hp{.01};
  const auto g = 2 / std::sqrt(std::numbers::pi);
  const std::array<double, 1> eri{g};
  const std::array<SCFProblemView<double>, 2> problems{
      SCFProblemView<double>{e.Frame(), {se, {1, 1}}, {he, {1, 1}}, 0},
      SCFProblemView<double>{p.Frame(), {sp, {1, 1}}, {hp, {1, 1}}, 0}};
  std::array<double, 1> de{}, fe{}, ce{}, ee{}, oe{}, dp{}, fp{}, cp{}, ep{},
      op{};
  const std::array<SCFStateView<double>, 2> states{
      SCFStateView<double>{e.Frame(), 1, de, fe, ce, ee, oe},
      SCFStateView<double>{p.Frame(), 1, dp, fp, cp, ep, op}};
  const std::array ef{SCFOccupation{1, 0, 2}}, pf{SCFOccupation{1, 0, 1}};
  const std::array<std::span<const SCFOccupation>, 2> filling{ef, pf};
  Runtime runtime;
  ExecutionContext context(runtime);
  BudgetAllocator budget(mol.GetAllocator(), 16000000);
  const auto allocator = budget.GetAllocator();
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  const JKPlan<double> eplan(mol.View(), request, JKAlgorithm::kInCore,
                             GtoSymmetry::kS8, allocator, context, 16000000);
  const JKPlan<double> pplan(mol.View(), request, JKAlgorithm::kInCore,
                             GtoSymmetry::kS8, allocator, context, 16000000);
  JKWorkspace<double> ejk(eplan, 1, allocator), pjk(pplan, 1, allocator);
  const CrossSpeciesCoulombPlan cross(
      e, p, NDArray<const double, 4>(eri, {1, 1, 1, 1}),
      EinsumExecutionPolicy{});
  auto scratch = GtoAllocate<double>(
      allocator, SCFProductFunctional<W>::WorkspaceElements(1, 1));
  SCFProductFunctional<W> physical(e, p, problems, ejk, pjk, cross,
                                   scratch.Span(), {}, 0.);
  struct Counted {
    SCFProductFunctional<W>& physical;
    BudgetAllocator<>& budget;
    std::optional<std::size_t> allocations;
    std::size_t calls = 0;
    void ValidateStates(
        const std::array<SCFStateView<double>, 2>& current) const {
      physical.ValidateStates(current);
    }
    double ClassicalEnergy() const {
      return physical.ClassicalEnergy();
    }
    auto Scratch() const {
      return physical.Scratch();
    }
    void ValidateOccupations(
        const std::array<std::span<const SCFOccupation>, 2>& f) const {
      physical.ValidateOccupations(f);
    }
    void operator()(const std::array<SCFStateView<double>, 2>& current,
                    std::span<double> effective) {
      if (!allocations) {
        allocations = budget.Stats().allocations;
      }
      ArrayRequire(*allocations == budget.Stats().allocations,
                   ArrayErrorCode::kWorkspace);
      ++calls;
      physical(current, effective);
    }
  } counted{physical, budget, {}, 0};
  const auto live = budget.Stats().live_bytes;
  SCFOptions options;
  options.max_cycles = 8;
  const auto result = RunProductSCFInto<W>(problems, states, filling, counted,
                                           allocator, options, 16000000);
  EXPECT_TRUE(result.iteration.converged);
  EXPECT_EQ(result.iteration.iterations, 2U);
  EXPECT_EQ(counted.calls, 3U);
  EXPECT_EQ(result.iteration.exact_fock_calls, 3U);
  EXPECT_EQ(result.ranks, (std::array<std::size_t, 2>{1, 1}));
  EXPECT_NEAR(result.particles[0], 2, 1e-13);
  EXPECT_NEAR(result.particles[1], 1, 1e-13);
  EXPECT_EQ(result.iteration.electrons, result.particles[0]);
  EXPECT_NEAR(result.iteration.energy, 2 * he[0] + hp[0] - g, 1e-12);
  EXPECT_NEAR(fe[0], he[0], 1e-12);
  EXPECT_NEAR(fp[0], hp[0] - 2 * g, 1e-12);
  EXPECT_EQ(result.workspace_bytes - result.metadata_bytes,
            result.controlled_peak_bytes);
  EXPECT_EQ(budget.Stats().live_bytes, live);
  const auto before_de = de, before_dp = dp, before_fe = fe, before_fp = fp;
  EXPECT_THROW(RunProductSCFInto<W>(problems, states, filling, physical,
                                    allocator, options, 1),
               ArrayError);
  EXPECT_EQ(de, before_de);
  EXPECT_EQ(dp, before_dp);
  EXPECT_EQ(fe, before_fe);
  EXPECT_EQ(fp, before_fp);
  EXPECT_THROW(
      RunProductSCFInto<W>(problems, states, filling, physical, allocator,
                           options, result.workspace_bytes - 1),
      ArrayError);
  EXPECT_EQ(de, before_de);
  EXPECT_EQ(dp, before_dp);
  auto wrong_filling = filling;
  const std::array empty_p{SCFOccupation{0, 0, 1}},
      double_p{SCFOccupation{1, 0, 2}};
  wrong_filling[1] = empty_p;
  EXPECT_THROW(RunProductSCFInto<W>(problems, states, wrong_filling, physical,
                                    allocator, options, 16000000),
               ArrayError);
  wrong_filling[1] = double_p;
  EXPECT_THROW(RunProductSCFInto<W>(problems, states, wrong_filling, physical,
                                    allocator, options, 16000000),
               ArrayError);
  EXPECT_EQ(de, before_de);
  EXPECT_EQ(dp, before_dp);
  std::array<double, 8> alias_eri{};
  alias_eri[0] = g;
  const auto old_eri = alias_eri;
  const CrossSpeciesCoulombPlan aliased_cross(
      e, p, NDArray<const double, 4>(alias_eri, {1, 1, 1, 1}),
      EinsumExecutionPolicy{});
  EXPECT_THROW((SCFProductFunctional<W>(e, p, problems, ejk, pjk, aliased_cross,
                                        alias_eri, {}, 0.)),
               ArrayError);
  EXPECT_EQ(alias_eri, old_eri);
  auto aliased = states;
  aliased[1].density = de;
  EXPECT_THROW(RunProductSCFInto<W>(problems, aliased, filling, physical,
                                    allocator, options, 16000000),
               ArrayError);
  EXPECT_EQ(de, before_de);
  const std::array<double, 1> delta_e{.05}, delta_p{-.13};
  std::array<double, 1> re{}, rp{};
  const std::array perturbation{NDArray<const double, 3>(delta_e, {1, 1, 1}),
                                NDArray<const double, 3>(delta_p, {1, 1, 1})};
  const std::array response{NDArray<double, 3>(re, {1, 1, 1}),
                            NDArray<double, 3>(rp, {1, 1, 1})};
  physical.ApplyDensityResponseInto(perturbation, response);
  EXPECT_NEAR(re[0], g * (.5 * delta_e[0] - delta_p[0]), 1e-13);
  EXPECT_NEAR(rp[0], -g * delta_e[0], 1e-13);
  const auto original_e = de[0], original_p = dp[0];
  constexpr double step = 1e-4;
  std::array<double, 2> effective{}, plus{}, minus{};
  de[0] = original_e + step * delta_e[0];
  dp[0] = original_p + step * delta_p[0];
  physical(states, effective);
  plus = effective;
  de[0] = original_e - step * delta_e[0];
  dp[0] = original_p - step * delta_p[0];
  physical(states, effective);
  minus = effective;
  EXPECT_NEAR((plus[0] - minus[0]) / (2 * step), re[0], 1e-10);
  EXPECT_NEAR((plus[1] - minus[1]) / (2 * step), rp[0], 1e-10);
  de[0] = original_e;
  dp[0] = original_p;
  context.Close();
  runtime.Shutdown();
}

TEST(MeanField, ProductKeepsPhysicalResponseAndCanonicalProtonVirtuals) {
  using W = ProductReference<RhfWaveFunction, ProductProtonReference>;
  auto ae = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\nEND", "e",
                                   SystemAllocator());
  auto ap = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\nH S\n2 1\nEND",
                                   "p", SystemAllocator());
  ASSERT_TRUE(ae);
  ASSERT_TRUE(ap);
  const auto me = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Bohr()
                      .Basis(ae.Value().View())
                      .MaxMemory(16)
                      .Build();
  const auto mp = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Bohr()
                      .Basis(ap.Value().View())
                      .MaxMemory(16)
                      .Build();
  const SpeciesSpec<ElectronSpecies> e(me, 2, 1);
  const SpeciesSpec<ProtonSpecies> p(mp, 1, 1836.1526737600675);
  const std::array<double, 1> se{1}, he{-1.5};
  const auto off = std::pow(2 * std::sqrt(2.) / 3, 1.5);
  const std::array<double, 4> sp{1, off, off, 1};
  std::array<double, 4> hp{.2, .3, .3, .8};
  const std::array<SCFProblemView<double>, 2> problems{
      SCFProblemView<double>{e.Frame(), {se, {1, 1}}, {he, {1, 1}}, 0},
      SCFProblemView<double>{p.Frame(), {sp, {2, 2}}, {hp, {2, 2}}, 0}};
  std::array<double, 1> de{2}, fe{}, ce{1}, ee{}, oe{2};
  std::array<double, 4> dp{1, 0, 0, 0}, fp{}, cp{1, 0, 0, 1};
  std::array<double, 2> ep{}, op{1, 0};
  const std::array<SCFStateView<double>, 2> states{
      SCFStateView<double>{e.Frame(), 1, de, fe, ce, ee, oe},
      SCFStateView<double>{p.Frame(), 1, dp, fp, cp, ep, op}};
  const std::array ef{SCFOccupation{1, 0, 2}}, pf{SCFOccupation{1, 0, 1}};
  const std::array<std::span<const SCFOccupation>, 2> filling{ef, pf};
  Runtime runtime;
  ExecutionContext context(runtime);
  BudgetAllocator budget(me.GetAllocator(), 16000000);
  const auto allocator = budget.GetAllocator();
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  std::array<double, 4> g{};
  CrossSpeciesIntegralsInto(e, p, request, NDArray<double, 4>(g, {1, 1, 2, 2}),
                            allocator, 16000000);
  const JKPlan<double> eplan(me.View(), request, JKAlgorithm::kInCore,
                             GtoSymmetry::kS8, allocator, context, 16000000);
  const JKPlan<double> pplan(mp.View(), request, JKAlgorithm::kInCore,
                             GtoSymmetry::kS8, allocator, context, 16000000);
  JKWorkspace<double> ejk(eplan, 1, allocator), pjk(pplan, 1, allocator);
  const CrossSpeciesCoulombPlan cross(
      e, p, NDArray<const double, 4>(g, {1, 1, 2, 2}), EinsumExecutionPolicy{});
  auto work = GtoAllocate<double>(
      allocator, SCFProductFunctional<W>::WorkspaceElements(1, 2));
  SCFProductFunctional<W> physical(e, p, problems, ejk, pjk, cross, work.Span(),
                                   {}, 0.);
  std::array<double, 5> effective{};
  physical(states, effective);
  // The self-potential annihilates the occupied orbital, while its virtual
  // block survives in physical F. The iteration operator is a separate gauge.
  EXPECT_NEAR(fp[0], effective[1], 1e-13);
  EXPECT_NEAR(fp[2], effective[3], 1e-13);
  EXPECT_GT(std::abs(fp[3] - effective[4]), .01);
  const std::array<double, 1> delta_e{.04};
  const std::array<double, 4> delta_p{.02, .03, .03, -.01};
  std::array<double, 1> re{};
  std::array<double, 4> rp{};
  const std::array perturbation{NDArray<const double, 3>(delta_e, {1, 1, 1}),
                                NDArray<const double, 3>(delta_p, {1, 2, 2})};
  const std::array response{NDArray<double, 3>(re, {1, 1, 1}),
                            NDArray<double, 3>(rp, {1, 2, 2})};
  physical.ApplyDensityResponseInto(perturbation, response);
  const auto old_e = de;
  const auto old_p = dp;
  std::array<double, 5> plus{}, minus{};
  constexpr double step = 1e-4;
  for (int sign : {1, -1}) {
    de[0] = old_e[0] + sign * step * delta_e[0];
    for (std::size_t i = 0; i < 4; ++i) {
      dp[i] = old_p[i] + sign * step * delta_p[i];
    }
    physical(states, effective);
    auto& values = sign > 0 ? plus : minus;
    values[0] = fe[0];
    std::ranges::copy(fp, values.begin() + 1);
  }
  EXPECT_NEAR((plus[0] - minus[0]) / (2 * step), re[0], 1e-10);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR((plus[i + 1] - minus[i + 1]) / (2 * step), rp[i], 1e-10);
  }
  de = old_e;
  dp = old_p;
  const auto old_hp = hp;
  const std::array aliased{response[0], NDArray<double, 3>(hp, {1, 2, 2})};
  EXPECT_THROW(physical.ApplyDensityResponseInto(perturbation, aliased),
               ArrayError);
  EXPECT_EQ(hp, old_hp);
  SCFOptions options;
  options.max_cycles = 32;
  const auto result = RunProductSCFInto<W>(problems, states, filling, physical,
                                           allocator, options, 16000000);
  ASSERT_TRUE(result.iteration.converged);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      double value = 0;
      for (std::size_t a = 0; a < 2; ++a) {
        for (std::size_t b = 0; b < 2; ++b) {
          value += cp[a * 2 + i] * fp[a * 2 + b] * cp[b * 2 + j];
        }
      }
      EXPECT_NEAR(value, i == j ? ep[i] : 0., 1e-9);
    }
  }
  // Local public kernels reject stale/unprepared spaces and writable aliases.
  SCFWorkspace<double> local(2, 1, allocator, options);
  const SCFPreparedReference<ProductProtonReference,
                             AoSpace<ProtonSpecies, SpatialAo, double>>
      orbitals;
  std::array<double, 4> op_fock{};
  EXPECT_THROW(local.AdvanceLocalInto(problems[1], pf, states[1], op_fock,
                                      false, orbitals),
               ArrayError);
  auto local_options = options;
  local_options.max_cycles = 1;
  SCFWorkspace<double> prepared(2, 1, allocator, local_options);
  const auto core = [&](SCFStateView<double> state, std::span<double> output) {
    CopyInto(problems[1].hcore, state.Fock(0));
    CopyInto(problems[1].hcore, state.Matrix(output, 0));
  };
  (void)prepared.Run(problems[1], pf, states[1], core, false, orbitals);
  auto wrong = problems[1];
  wrong.frame.identity[0] ^= 1;
  EXPECT_THROW(
      prepared.AdvanceLocalInto(wrong, pf, states[1], op_fock, false, orbitals),
      ArrayError);
  const auto saved = cp;
  EXPECT_THROW(prepared.AdvanceLocalInto(problems[1], pf, states[1], cp, false,
                                         orbitals),
               ArrayError);
  EXPECT_EQ(cp, saved);
  SCFReport metrics;
  EXPECT_THROW(prepared.AccumulateLocalResidualsInto(
                   problems[1], states[1], op_fock, dp, metrics,
                   [](std::size_t, double&, double&) {}),
               ArrayError);
  context.Close();
  runtime.Shutdown();
}

TEST(MeanField, ProductDefinitionKeepsCountsMassAndClassicalSourcesSeparate) {
  auto parsed = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\nEND",
                                       "product", SystemAllocator());
  ASSERT_TRUE(parsed);
  const auto& data = parsed.Value();
  const auto mol = Mole::Create()
                       .Atom("H", -.2, 0, 0)
                       .Atom("H", .2, 0, 0)
                       .Bohr()
                       .Basis(data.View())
                       .MaxMemory(16)
                       .Build();
  const SpeciesSpec<ElectronSpecies> e(mol, 3, 1);
  const SpeciesSpec<ProtonSpecies> p(mol, 1, 1836.1526737600675);
  EXPECT_EQ(mol.View().electrons, 2U);
  EXPECT_EQ(e.Particles(), 3U);
  EXPECT_EQ(p.Particles(), 1U);
  EXPECT_EQ(p.Frame().dimension, 2U);
  EXPECT_NE(e.Identity(), p.Identity());
  const std::array<std::size_t, 1> first{0};
  const ClassicalSources sources(mol, first);
  const PhysicalSystem original(sources, e, p);
  const SpeciesSpec<ProtonSpecies> heavier(mol, 1, 2000), two(mol, 2, p.Mass());
  EXPECT_NE(original.Identity(),
            PhysicalSystem(sources, e, heavier).Identity());
  EXPECT_NE(original.Identity(), PhysicalSystem(sources, e, two).Identity());
  EXPECT_NE(original.Identity(),
            PhysicalSystem(ClassicalSources{}, e, p).Identity());
  EXPECT_EQ(std::get<0>(original.Spaces()).Frame(), e.Frame());
  EXPECT_EQ(std::get<1>(original.Spaces()).Frame(), p.Frame());
  EXPECT_EQ(sources.Energy(), 0.);
  EXPECT_EQ(sources.Size(), 1U);
  EXPECT_EQ(mol.View().centers[0].charge, 1U);
  EXPECT_EQ(mol.View().centers[1].charge, 1U);
  EXPECT_THROW((SpeciesSpec<ProtonSpecies>(mol, 3, p.Mass())), ArrayError);
  EXPECT_THROW((SpeciesSpec<ElectronSpecies>(mol, 1, 0)), ArrayError);
  EXPECT_THROW((SpeciesSpec<ElectronSpecies>(
                   mol, 1, std::numeric_limits<double>::denorm_min())),
               ArrayError);
  EXPECT_THROW((SpeciesSpec<ElectronSpecies>(
                   mol, 1, std::numeric_limits<double>::infinity())),
               ArrayError);
  const std::array<std::size_t, 2> duplicate{0, 0};
  EXPECT_THROW((ClassicalSources(mol, duplicate)), ArrayError);
}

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

TEST(MeanField, OrderedCrossContractionIncludesBothMixedResponseDirections) {
  auto ae = BasisData::ParseNwchem("BASIS SPHERICAL\nH S\n1 1\nH S\n2 1\nEND",
                                   "e", SystemAllocator());
  auto ap = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n.7 1\nH S\n1.1 1\nH S\n2 1\nEND", "p",
      SystemAllocator());
  ASSERT_TRUE(ae);
  ASSERT_TRUE(ap);
  const auto me = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Bohr()
                      .Basis(ae.Value().View())
                      .MaxMemory(16)
                      .Build();
  const auto mp = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Bohr()
                      .Basis(ap.Value().View())
                      .MaxMemory(16)
                      .Build();
  const SpeciesSpec<ElectronSpecies> e(me, 3, 1);
  const SpeciesSpec<ProtonSpecies> p(mp, 1, 1836.1526737600675);
  std::array<double, 36> g{};
  for (std::size_t i = 0; i < g.size(); ++i) {
    g[i] = static_cast<double>(i + 1) / 37;
  }
  std::array<double, 4> da{.2, .3, -.4, .7}, db{.6, -.2, .1, .5}, js{},
      expected_s{};
  std::array<double, 9> dp{.1, .2, -.1, .7, .4, -.2, .5, .3, .9}, jt{},
      expected_t{};
  std::array<double, 13> work{};
  work.fill(std::numeric_limits<double>::quiet_NaN());
  const std::array ds{SpeciesDensityView<ElectronSpecies>(
                          e, NDArray<const double, 2>(da, {2, 2})),
                      SpeciesDensityView<ElectronSpecies>(
                          e, NDArray<const double, 2>(db, {2, 2}))};
  const std::array dt{SpeciesDensityView<ProtonSpecies>(
      p, NDArray<const double, 2>(dp, {3, 3}))};
  const CrossSpeciesCoulombPlan plan(
      e, p, NDArray<const double, 4>(g, {2, 2, 3, 3}), EinsumExecutionPolicy{});
  EXPECT_EQ(plan.WorkspaceElements(), 13U);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      for (std::size_t k = 0; k < 3; ++k) {
        for (std::size_t l = 0; l < 3; ++l) {
          const auto v = g[((i * 2 + j) * 3 + k) * 3 + l];
          expected_s[i * 2 + j] += v * dp[l * 3 + k];
          expected_t[k * 3 + l] += v * (da[j * 2 + i] + db[j * 2 + i]);
        }
      }
    }
  }
  plan.ComputeInto(ds, dt, {js, {2, 2}}, {jt, {3, 3}}, work);
  for (std::size_t i = 0; i < js.size(); ++i) {
    EXPECT_NEAR(js[i], expected_s[i], 1e-13);
  }
  for (std::size_t i = 0; i < jt.size(); ++i) {
    EXPECT_NEAR(jt[i], expected_t[i], 1e-13);
  }
  double forward = 0, reverse = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      forward += (da[j * 2 + i] + db[j * 2 + i]) * js[i * 2 + j];
    }
  }
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      reverse += dp[j * 3 + i] * jt[i * 3 + j];
    }
  }
  EXPECT_NEAR(plan.Energy(ds, NDArray<const double, 2>(js, {2, 2})), forward,
              1e-13);
  EXPECT_NEAR(forward, reverse, 1e-13);
  std::array<double, 4> fa{}, fb{};
  std::array<double, 9> fp{};
  const std::array out_e{NDArray<double, 2>(fa, {2, 2}),
                         NDArray<double, 2>(fb, {2, 2})};
  const std::array out_p{NDArray<double, 2>(fp, {3, 3})};
  using W = ProductReference<UhfWaveFunction, ProductProtonReference>;
  using Eval =
      TermEvaluator<CrossSpeciesCoulomb<ElectronSpecies, ProtonSpecies>,
                    typename ReferenceTraits<W>::Closure,
                    std::tuple<SpatialAo, SpatialAo>>;
  Eval::AccumulateInto({.75}, NDArray<const double, 2>(js, {2, 2}),
                       NDArray<const double, 2>(jt, {3, 3}), out_e, out_p);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(fa[i], -.75 * js[i], 1e-13);
    EXPECT_NEAR(fb[i], -.75 * js[i], 1e-13);
  }
  for (std::size_t i = 0; i < 9; ++i) {
    EXPECT_NEAR(fp[i], -.75 * jt[i], 1e-13);
  }
  js.fill(5);
  jt.fill(6);
  EXPECT_THROW(plan.ComputeInto(ds, dt, {js, {2, 2}}, {jt, {3, 3}},
                                std::span(work).first(12)),
               ArrayError);
  EXPECT_EQ(js, (std::array<double, 4>{5, 5, 5, 5}));
  const auto old_da = da;
  const auto old_g = g;
  EXPECT_THROW(plan.ComputeInto(ds, dt, {da, {2, 2}}, {jt, {3, 3}}, work),
               ArrayError);
  EXPECT_EQ(da, old_da);
  EXPECT_THROW(plan.ComputeInto(ds, dt, {js, {2, 2}}, {jt, {3, 3}},
                                std::span(g).first(13)),
               ArrayError);
  EXPECT_EQ(g, old_g);
  EXPECT_EQ(jt, (std::array<double, 9>{6, 6, 6, 6, 6, 6, 6, 6, 6}));
  const std::array reversed{
      SpeciesDensityView<ElectronSpecies>(
          e, NDArray<const double, 2>(da, {2, 2}, {-2, 1}, 2)),
      ds[1]};
  expected_t.fill(0);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      for (std::size_t k = 0; k < 3; ++k) {
        for (std::size_t l = 0; l < 3; ++l) {
          expected_t[k * 3 + l] += g[((i * 2 + j) * 3 + k) * 3 + l] *
                                   (da[(1 - j) * 2 + i] + db[j * 2 + i]);
        }
      }
    }
  }
  plan.ComputeInto(reversed, dt, {js, {2, 2}}, {jt, {3, 3}}, work);
  for (std::size_t i = 0; i < 9; ++i) {
    EXPECT_NEAR(jt[i], expected_t[i], 1e-13);
  }
}
TEST(MeanField, MixedShellBatchesAndIndependentWorkspacePreserveFrames) {
  constexpr std::array ea{1., 1.5, 3.}, pa{.7, 1.1, 2.};
  auto ae = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n1 1\nH S\n1.5 1\nH S\n3 1\nEND", "e",
      SystemAllocator());
  auto ap = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nH S\n.7 1\nH S\n1.1 1\nH S\n2 1\nEND", "p",
      SystemAllocator());
  ASSERT_TRUE(ae);
  ASSERT_TRUE(ap);
  const auto me = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Bohr()
                      .Basis(ae.Value().View())
                      .MaxMemory(16)
                      .Build();
  const auto mp = Mole::Create()
                      .Atom("H", 0, 0, 0)
                      .Bohr()
                      .Basis(ap.Value().View())
                      .MaxMemory(16)
                      .Build();
  const SpeciesSpec<ElectronSpecies> e(me, 2, 1), wrong(mp, 2, 1);
  const SpeciesSpec<ProtonSpecies> p(mp, 1, 1836.1526737600675);
  BudgetAllocator budget(me.GetAllocator(), 16000000);
  std::array<double, 81> eri{};
  GtoRequest request(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                     AoRepresentation::kSpherical);
  request.memory_mode = GtoMemoryMode::kAllowExternal;
  CrossSpeciesIntegralsInto(e, p, request,
                            NDArray<double, 4>(eri, {3, 3, 3, 3}),
                            budget.GetAllocator(), 16000000);
  // 81 distinct shell tasks cross the engine's batch boundary. This oracle
  // uses normalized primitive Gaussians directly, independently of GTO maps.
  const auto norm = [](double a) {
    return std::pow(2 * a / std::numbers::pi, .75);
  };
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      for (std::size_t k = 0; k < 3; ++k) {
        for (std::size_t l = 0; l < 3; ++l) {
          const auto a = ea[i] + ea[j], b = pa[k] + pa[l];
          const auto expected = 2 * std::pow(std::numbers::pi, 2.5) /
                                (a * b * std::sqrt(a + b)) * norm(ea[i]) *
                                norm(ea[j]) * norm(pa[k]) * norm(pa[l]);
          EXPECT_NEAR(eri[((i * 3 + j) * 3 + k) * 3 + l], expected, 2e-13);
        }
      }
    }
  }
  const CrossSpeciesCoulombPlan plan(
      e, p, NDArray<const double, 4>(eri, {3, 3, 3, 3}),
      EinsumExecutionPolicy{});
  std::array<double, 9> de{}, dp{};
  de[0] = 2;
  dp[0] = 1;
  const std::array ds{SpeciesDensityView<ElectronSpecies>(
      e, NDArray<const double, 2>(de, {3, 3}))};
  const std::array dt{SpeciesDensityView<ProtonSpecies>(
      p, NDArray<const double, 2>(dp, {3, 3}))};
  std::array<double, 9> js{}, jt{};
  std::array<double, 18> scratch{};
  js.fill(11);
  jt.fill(12);
  const std::array bad{SpeciesDensityView<ElectronSpecies>(
      wrong, NDArray<const double, 2>(de, {3, 3}))};
  EXPECT_THROW(plan.ComputeInto(bad, dt, {js, {3, 3}}, {jt, {3, 3}}, scratch),
               ArrayError);
  EXPECT_EQ(js[0], 11);
  EXPECT_EQ(jt[0], 12);
  plan.ComputeInto(ds, dt, {js, {3, 3}}, {jt, {3, 3}}, scratch);
  const auto calls = budget.Stats().allocations;
  std::array<std::array<double, 9>, 2> parallel_s{}, parallel_t{};
  std::array<std::array<double, 18>, 2> parallel_scratch{};
  std::array<bool, 2> success{};
  const auto caps = ConfiguredBlasCapabilities();
  if (caps.concurrent_calls == BlasSupport::kSupported &&
      (caps.local_thread_override || caps.fixed_threads == 1)) {
#pragma omp parallel for num_threads(2)
    for (int i = 0; i < 2; ++i) {
      try {
        plan.ComputeInto(ds, dt, {parallel_s[i], {3, 3}},
                         {parallel_t[i], {3, 3}}, parallel_scratch[i]);
        success[i] = true;
      } catch (...) {
        success[i] = false;
      }
    }
    for (std::size_t i = 0; i < 2; ++i) {
      ASSERT_TRUE(success[i]);
      EXPECT_EQ(parallel_s[i], js);
      EXPECT_EQ(parallel_t[i], jt);
    }
  }
  EXPECT_EQ(budget.Stats().allocations, calls);
  EXPECT_EQ(budget.Stats().live_bytes, 0U);
}
#endif

}  // namespace autoqc
