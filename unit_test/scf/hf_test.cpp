#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "mol/basis.hpp"
#include "mol/gto.hpp"
#include "mol/gto_backend.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole.hpp"
#include "mol/mole_io.hpp"
#include "scf/atomic.hpp"
#include "scf/checkpoint.hpp"
#include "scf/dhf.hpp"
#include "scf/dirac.hpp"
#include "scf/driver.hpp"
#include "scf/ghf.hpp"
#include "scf/guess.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/kdiis.hpp"
#include "scf/krhf.hpp"
#include "scf/mean_field.hpp"
#include "scf/newton.hpp"
#include "scf/rhf.hpp"
#include "scf/rkb.hpp"
#include "scf/rohf.hpp"
#include "scf/smh.hpp"
#include "scf/soscf.hpp"
#include "scf/uhf.hpp"
#include "scf/x2c.hpp"
#include "scf/x2camf.hpp"
#include "scf/x2chf.hpp"
#include "scf/x2csap.hpp"
#include "scf/x2csnso.hpp"
#include "utils/allocator.hpp"
#include "utils/cast.hpp"
#include "utils/eigensolver.hpp"
#include "utils/lapack.hpp"
#include "utils/msg.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "utils/resources.hpp"
#include "utils/scratch.hpp"

namespace autoqc {

TEST(HF, RkbMetricRetainsCouplingsAndAppliesTheGlobalCutoff) {
  using C = std::complex<double>;
  constexpr auto n = 192UZ, nn = n * n;
  const AOFrame frame{
      {}, AoRepresentation::kSpinor, n, AOFrameLayout::kRkb, .01};
  BudgetAllocator budget(SystemAllocator(), 64'000'000);
  auto data = GtoAllocate<C>(budget.GetAllocator(), 5 * nn);
  const auto buf = data.Span();
  std::ranges::fill(buf, C{});
  const NDArray<C, 2> s(buf.first(nn), {n, n}), h(buf.subspan(nn, nn), {n, n});
  for (auto i = 0UZ; i < n; ++i) {
    s.At({i, i}) = i < n / 2 ? 1. : 4.;
    h.At({i, i}) = i == 0 || i == n / 2 ? 0. : 8.;
  }
  h.At({0, n / 2}) = C{0, 2};
  h.At({n / 2, 0}) = C{0, -2};
  std::array<double, n> eps{}, occ{};
  SCFStateView<C> state{frame,
                        1,
                        buf.subspan(2 * nn, nn),
                        buf.subspan(3 * nn, nn),
                        buf.subspan(4 * nn, nn),
                        eps,
                        occ};
  SCFOptions options;
  options.mixing.history = 6;
  constexpr SCFWorkspace<C>::Plan minimum(n, 1, 6);
  constexpr auto need = minimum.Bytes();
  constexpr auto backing = need - sizeof(SCFWorkspace<C>);
  static_assert(minimum.numeric.counts[2] == EighWorkspace<C>(n, false).scalar);
  static_assert(SCFWorkspace<double, true, true>::Plan(
                    31, 2, 6, true, 0, EighDriver::kDivideConquer)
                    .numeric.used == 8);
  BudgetAllocator tight(SystemAllocator(), backing);
  EXPECT_THROW(
      (void)SCFWorkspace<C>(n, 1, tight.GetAllocator(), options, need - 1),
      ArrayError);
  EXPECT_EQ(tight.Stats().allocations, 0UZ);
  SCFWorkspace<C> minimum_work(n, 1, tight.GetAllocator(), options, need);
  ASSERT_EQ(minimum_work.Bytes(), need);
  EXPECT_EQ(tight.Stats().live_bytes, backing);
  SCFWorkspace<C> work(n, 1, budget.GetAllocator(), options);
  const auto build = [&](SCFStateView<C> current, std::span<C> effective) {
    std::ranges::copy(h.Storage(), current.fock.begin());
    std::ranges::copy(current.fock, effective.begin());
  };
  const std::array filling{SCFOccupation{1}};
  const auto check = [&](auto& workspace, double coupling, std::size_t rank) {
    s.At({0, n / 2}) = C{0, 2 * coupling};
    s.At({n / 2, 0}) = C{0, -2 * coupling};
    const SCFProblemView<C> problem{frame, s.AsConst(), h.AsConst()};
    const auto report = workspace.Run(problem, filling, state, build, false,
                                      SCFIndependentOrbitals{}, nullptr);
    EXPECT_TRUE(report.converged);
    EXPECT_EQ(report.rank, rank);
    EXPECT_NEAR(report.energy, -1. / (1. - coupling), 1e-11);
    EXPECT_LT(report.orthogonality_error, 1e-11);
  };
  for (auto* workspace : {&work, &minimum_work}) {
    s.At({1, 1}) = 1.;
    check(*workspace, 0, n);
    check(*workspace, .25, n);
    s.At({1, 1}) = 2 * options.overlap_cutoff;
    check(*workspace, 0, n - 1);
  }
  EXPECT_EQ(tight.Stats().peak_bytes, backing);
#if defined(AUTOQC_USE_ZQUATEV)
  // S and H are two time-reversed copies of the same L/S pencil.
  constexpr auto k = n / 4;
  std::array<std::size_t, n> order{};
  for (auto i = 0UZ; i < n; ++i) {
    order[i] = (2 * (i / k % 2) + i / (2 * k)) * k + i % k;
  }
  auto storage = GtoAllocate<C>(budget.GetAllocator(), 5 * nn);
  std::array<double, n> levels{};
  const auto matrix = NDArray<C, 2>(storage.Span().first(nn), {n, n});
  const SCFKramersOrbitalsFor<RkbSCFOrbitals> kr(
      frame, order, {storage.Span().subspan(nn), levels, {}});
  s.At({1, 1}) = 1.;
  h.At({k, k}) = h.At({3 * k, 3 * k}) = 0.;
  h.At({k, 3 * k}) = C{0, -2};
  h.At({3 * k, k}) = C{0, 2};
  const SCFProblemView<C> paired{frame, s.AsConst(), h.AsConst()};
  for (const auto d : {0., .25}) {
    s.At({0, 2 * k}) = s.At({3 * k, k}) = C{0, 2 * d};
    s.At({2 * k, 0}) = s.At({k, 3 * k}) = C{0, -2 * d};
    ASSERT_EQ(kr.Orthogonalize(paired, matrix, 1e-12), n);
    kr.Diagonalize(h.AsConst(), state, 0, {2}, matrix.AsConst());
    EXPECT_NEAR(eps[0], -1. / (1. - d), 1e-11);
    EXPECT_NEAR(eps[2], 1. / (1. + d), 1e-11);
  }
  s.At({0, 2 * k}) = s.At({3 * k, k}) = s.At({2 * k, 0}) = s.At({k, 3 * k}) =
      0.;
  s.At({0, 1}) = s.At({1, 0}) = s.At({k, k + 1}) = s.At({k + 1, k}) = .99;
  EXPECT_THROW(kr.Orthogonalize(paired, matrix, .01), ArrayError);
#endif
  // Borderline complex defects need the original magnitude check.
  h.At({0, 1}) = C{5e-11, 5e-11};
  EXPECT_NO_THROW(SCFCheckHermitian(h.AsConst(), 2));
  h.At({0, 1}) = C{6e-11, 6e-11};
  EXPECT_THROW(SCFCheckHermitian(h.AsConst(), 2), ArrayError);
  h.At({0, 1}) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(SCFCheckHermitian(h.AsConst(), 2), ArrayError);
}

TEST(HF, PySCFSpinorConvergenceChecksThePhysicalFockOnce) {
  SCFOptions options;
  options.max_cycles = 2;
  options.energy_tolerance = 1e-12;
  options.convergence = SCFConvergence::kPySCFSpinor;
  const auto run = [&](double final_energy, double final_gradient) {
    std::size_t diagonalizations = 0;
    const auto result = RunSCFCycles(
        options, {},
        [&](std::size_t cycle, SCFReport& report) {
          report.energy = cycle < 2 ? -1. : final_energy;
          report.gradient_norm = cycle < 2 ? 8e-7 : final_gradient;
          report.density_change = 1e-5;
          report.orthogonality_error = 1e-8;
        },
        [&](std::size_t cycle, bool canonicalize, double, SCFReport&) {
          EXPECT_EQ(canonicalize, cycle == 1);
          ++diagonalizations;
        },
        [](const SCFReport&) { return false; }, true);
    EXPECT_EQ(diagonalizations, 2U);
    EXPECT_EQ(result.iterations, 2U);
    return result.converged;
  };
  EXPECT_TRUE(run(-1. + 1e-8, 2e-6));
  EXPECT_TRUE(run(-1. + 5e-12, 4e-6));
  EXPECT_FALSE(run(-1. + 1e-8, 4e-6));
}

TEST(HF, SMHMacroRunUsesModelMicroStepsAndFinishesWithTrueFock) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.8)
                       .Bohr()
                       .Basis("6-31g", 0)
                       .MaxMemory(32)
                       .Build();
  SMHMicroOptions micro;
  micro.max_iterations = 3;
  ASSERT_EQ(mol.NumAOs(AoRepresentation::kSpherical), 4U);
  std::array<double, 256> eri{};
  Runtime runtime;
  ExecutionContext context(runtime);
  {
    const GtoPlan integrals(
        GtoRequest(GtoBackend::kLibcint, GtoOperator::kCoulomb,
                   AoRepresentation::kSpherical),
        mol.View(), GtoSymmetry::kS1, mol.GetAllocator());
    const NDArray<double, 4> output(eri, {4, 4, 4, 4});
    integrals.Into(mol.View(), output.AsDynamic(), mol.GetAllocator(), context);
  }
  context.Close();
  runtime.Shutdown();
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const auto check = [&](auto method) {
      method.WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm)
          .WithInitialGuess(InitialGuessKind::kCore);
      const auto reference = method.Run();
      const auto result = method.RunWithSMH(micro, NonrelativisticOneBody{}, 0);
      ASSERT_TRUE(reference.Report().converged);
      ASSERT_TRUE(result.Report().converged);
      EXPECT_GT(result.Report().smh_calls, 0U);
      EXPECT_GT(result.Report().smh_model_builds, result.Report().smh_calls);
      EXPECT_GT(result.Report().smh_iterations, 0U);
      EXPECT_EQ(result.Report().smh_fallbacks, 0U);
      EXPECT_EQ(result.Report().exact_fock_calls,
                result.Report().iterations + 1);
      EXPECT_LE(result.Report().smh_model_builds,
                result.Report().smh_calls * (micro.max_iterations + 1));
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 2e-10);
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
      EXPECT_LE(result.Report().orthogonality_error, 1e-9);
      EXPECT_NEAR(result.Report().electrons, 2, 1e-9);
      // Independent full-domain J/K sums, without the production JK/Fock
      // helper.
      double energy = NuclearRepulsion(mol.View()), maximum = 0, error_norm = 0,
             reference_norm = 0;
      for (std::size_t channel = 0; channel < result.Channels(); ++channel) {
        for (std::size_t p = 0; p < 4; ++p) {
          for (std::size_t q = 0; q < 4; ++q) {
            auto exact = result.Hcore().At({p, q});
            for (std::size_t r = 0; r < 4; ++r) {
              for (std::size_t s = 0; s < 4; ++s) {
                for (std::size_t spin = 0; spin < result.Channels(); ++spin) {
                  exact += eri[((p * 4 + q) * 4 + r) * 4 + s] *
                           result.Density(spin).At({r, s});
                }
                exact -= (result.Channels() == 1 ? .5 : 1) *
                         eri[((p * 4 + r) * 4 + s) * 4 + q] *
                         result.Density(channel).At({r, s});
              }
            }
            const auto error =
                std::abs(exact - result.Fock(channel).At({p, q}));
            maximum = std::max(maximum, error);
            error_norm = std::hypot(error_norm, error);
            reference_norm = std::hypot(reference_norm, std::abs(exact));
            EXPECT_LE(error, 1e-11);
            energy += .5 * std::real(result.Density(channel).At({q, p}) *
                                     (result.Hcore().At({p, q}) + exact));
          }
        }
      }
      EXPECT_NEAR(result.Report().energy, energy, 2e-11);
      msg::println(
          "SMH macro channels={} algorithm={} exact={} model={} energy={:.12f} "
          "fock_max_abs={:.9e} normalized_norm={:.9e}",
          result.Channels(), as<int>(algorithm),
          result.Report().exact_fock_calls, result.Report().smh_model_builds,
          result.Report().energy, maximum,
          error_norm / std::max(1., reference_norm));
    };
    check(RHF(mol));
    check(UHF(mol));
    check(ComplexRHF(mol));
  }
  const auto default_guess =
      RHF(mol).WithBackend(GtoBackend::kLibcint).RunWithSMH();
  EXPECT_TRUE(default_guess.Report().converged);
  EXPECT_NEAR(default_guess.Report().energy, -1.103225896869, 2e-10);
  SCFOptions short_run;
  short_run.max_cycles = 2;
  auto loose_model = micro;
  loose_model.density_tolerance = 1e100;
  const auto unfinished =
      RHF(mol)
          .WithBackend(GtoBackend::kLibcint)
          .WithInitialGuess(InitialGuessKind::kCore)
          .WithOptions(short_run)
          .RunWithSMH(loose_model, NonrelativisticOneBody{}, 0);
  EXPECT_FALSE(unfinished.Report().converged);
  EXPECT_GT(unfinished.Report().smh_calls, 0U);
  EXPECT_EQ(unfinished.Report().exact_fock_calls, 2U);
  EXPECT_THROW(RHF(mol).WithSOSCF().RunWithSMH(), ArrayError);
}

template <class Model>
concept AtomicDiracModelForTest =
    requires(const Mole& atom, GtoRequest request, Model model) {
      MakeAtomicDiracReference(atom, request, model);
    };
static_assert(AtomicDiracModelForTest<RkbHamiltonian<>>);
static_assert(!AtomicDiracModelForTest<DiracOptions>);

static_assert(std::is_base_of_v<SFX2C1ePolicy, SFX2CSAP<>>);
static_assert(!std::is_convertible_v<X2CSAP<>*, SFX2C1ePolicy*>);

static_assert(SNSOParameter<SNSOScheme::kBoettger>(7, 1) == 280);
static_assert(SNSOParameter<SNSOScheme::kDC>(8, 118) == 408);
static_assert(SNSOParameter<SNSOScheme::kDCB>(8, 118) == 416);
static_assert(SNSOParameter<SNSOScheme::kRowDependent>(1, 18) == 2.95);
static_assert(SNSOParameter<SNSOScheme::kRowDependent>(1, 19) == 3.09);
static_assert(SNSOParameter<SNSOScheme::kRowDependent>(3, 87) == 30.61);

static_assert(std::is_base_of_v<HartreeFock<RHF, double>, RHF>);
static_assert(std::is_base_of_v<HartreeFock<UHF, double>, UHF>);
static_assert(std::is_base_of_v<HartreeFock<ROHF, double>, ROHF>);
static_assert(std::is_base_of_v<HartreeFock<GHF, std::complex<double>>, GHF>);
static_assert(
    std::is_base_of_v<HartreeFock<DHF<>, std::complex<double>>, DHF<>>);
static_assert(!std::is_polymorphic_v<DHF<>>);
static_assert(!std::is_polymorphic_v<RHF> && !std::is_polymorphic_v<GHF>);
static_assert(
    std::is_same_v<decltype(std::declval<UHF&>().WithOptions({}).WithSpin(1)),
                   UHF&>);
static_assert(
    std::is_same_v<decltype(std::declval<GHF&>().WithJK(JKAlgorithm::kDirect)),
                   GHF&>);

TEST(HF, WaterDIISClosesTheNonlinearIteration) {
  const auto mol = Mole::Create()
                       .Atom("O", 0, 0, 0)
                       .Atom("H", 0, 1.43, 1.11)
                       .Atom("H", 0, -1.43, 1.11)
                       .Bohr()
                       .Basis("sto-3g")
                       .Build();
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    const auto result =
        RHF(mol).WithBackend(GtoBackend::kLibcint).WithJK(algorithm).Run();
    ASSERT_TRUE(result.Report().converged);
    EXPECT_NEAR(result.Report().energy, -74.963082955730883, 1e-9);
    EXPECT_NEAR(result.Report().electrons, 10, 1e-10);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_GT(result.Report().exact_fock_calls, 3U);
  }
}

TEST(HF, RestrictedOpenShellEffectiveFockAndOrbitalDerivative) {
  const AOFrame frame{{}, AoRepresentation::kSpherical, 3};
  std::array<double, 9> overlap{1, 0, 0, 0, 2, 0, 0, 0, 3}, hcore{};
  std::array<double, 18> d{}, f{}, c{}, errors{}, effective{};
  std::array<double, 36> scratch{};
  std::array<double, 6> energies{}, occupations{};
  const SCFStateView<double> state{frame, 2, d, f, c, energies, occupations};
  const SCFProblemView<double> problem{
      frame, NDArray<const double, 2>(overlap, {3, 3}),
      NDArray<const double, 2>(hcore, {3, 3}), 0};
  const auto ca = std::cos(.31), sa = std::sin(.31), cb = std::cos(.47),
             sb = std::sin(.47);
  const std::array rotation{ca,       -sa * cb, sa * sb, sa, ca * cb,
                            -ca * sb, 0.,       sb,      cb};
  const std::array filling{SCFOccupation{2, 0, 1}, SCFOccupation{1, 0, 1}};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    for (std::size_t p = 0; p < 3; ++p) {
      for (std::size_t q = 0; q < 3; ++q) {
        c[spin * 9 + p * 3 + q] =
            rotation[p * 3 + q] / std::sqrt(as<double>(p + 1));
        f[spin * 9 + p * 3 + q] =
            std::sin(as<double>((p + q + 1) * (spin + 1)));
        for (std::size_t i = 0; i < filling[spin].count; ++i) {
          d[spin * 9 + p * 3 + q] += rotation[p * 3 + i] * rotation[q * 3 + i] /
                                     std::sqrt(as<double>((p + 1) * (q + 1)));
        }
      }
    }
  }
  ROHF::ValidateInitial(problem, filling, state, true, state.Matrix(scratch, 0),
                        state.Matrix(scratch, 1));
  ROHF::EffectiveFockInto(problem, state, filling, scratch, effective);
  std::array<double, 18> mo_fock{};
  for (std::size_t spin = 0; spin < 2; ++spin) {
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t p = 0; p < 3; ++p) {
          for (std::size_t q = 0; q < 3; ++q) {
            mo_fock[spin * 9 + i * 3 + j] +=
                c[p * 3 + i] * f[spin * 9 + p * 3 + q] * c[q * 3 + j];
          }
        }
        errors[spin * 9 + i * 3 + j] = mo_fock[spin * 9 + i * 3 + j] *
                                       (as<double>(j < filling[spin].count) -
                                        as<double>(i < filling[spin].count));
      }
    }
  }
  for (std::size_t p = 0; p < 3; ++p) {
    for (std::size_t q = 0; q < 3; ++q) {
      double expected = 0;
      for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
          auto value = .5 * (mo_fock[i * 3 + j] + mo_fock[9 + i * 3 + j]);
          if ((i == 0 && j == 1) || (i == 1 && j == 0)) {
            value = mo_fock[9 + i * 3 + j];
          }
          if ((i == 1 && j == 2) || (i == 2 && j == 1)) {
            value = mo_fock[i * 3 + j];
          }
          expected += as<double>((p + 1) * (q + 1)) * c[p * 3 + i] * value *
                      c[q * 3 + j];
        }
      }
      EXPECT_NEAR(effective[p * 3 + q], expected, 1e-12);
      EXPECT_EQ(effective[p * 3 + q], effective[9 + p * 3 + q]);
    }
  }
  const auto separate = errors;
  ROHF::MergeErrors(state, errors);
  for (std::size_t i = 0; i < 9; ++i) {
    EXPECT_EQ(errors[i], separate[i] + separate[i + 9]);
    EXPECT_EQ(errors[i + 9], 0);
  }
  for (std::size_t a = 0; a < 3; ++a) {
    for (std::size_t b = a + 1; b < 3; ++b) {
      const auto energy = [&](double angle) {
        auto rotated = c;
        for (std::size_t p = 0; p < 3; ++p) {
          rotated[p * 3 + a] =
              std::cos(angle) * c[p * 3 + a] + std::sin(angle) * c[p * 3 + b];
          rotated[p * 3 + b] =
              std::cos(angle) * c[p * 3 + b] - std::sin(angle) * c[p * 3 + a];
        }
        double value = 0;
        for (std::size_t spin = 0; spin < 2; ++spin) {
          for (std::size_t i = 0; i < filling[spin].count; ++i) {
            for (std::size_t p = 0; p < 3; ++p) {
              for (std::size_t q = 0; q < 3; ++q) {
                value += rotated[p * 3 + i] * f[spin * 9 + p * 3 + q] *
                         rotated[q * 3 + i];
              }
            }
          }
        }
        return value;
      };
      EXPECT_NEAR((energy(1e-5) - energy(-1e-5)) / 2e-5, 2 * errors[b * 3 + a],
                  1e-9);
    }
  }
  // A common-orbital initial determinant is required; no silent projection.
  d[0] += .1;
  EXPECT_THROW(
      ROHF::ValidateInitial(problem, filling, state, true,
                            state.Matrix(scratch, 0), state.Matrix(scratch, 1)),
      ArrayError);
}

#ifdef AUTOQC_USE_HDF5
TEST(HF, CheckpointRestartsInterruptedCalculationAndRejectsWrongDefinition) {
  const auto molecule = Mole::Create()
                            .Atom("Li", 0, 0, 0)
                            .Bohr()
                            .Basis("sto-3g")
                            .MaxMemory(32)
                            .Build();
  const auto check = [&](auto make_method, const char* label) {
    SCOPED_TRACE(label);
    SCFOptions options;
    options.max_cycles = 2;
    const auto interrupted = make_method(molecule)
                                 .WithBackend(GtoBackend::kLibcint)
                                 .WithOptions(options)
                                 .Run();
    ASSERT_FALSE(interrupted.Report().converged);
    const auto uninterrupted =
        make_method(molecule).WithBackend(GtoBackend::kLibcint).Run();
    ASSERT_TRUE(uninterrupted.Report().converged);
    Runtime runtime;
    ExecutionContext context(runtime);
    {
      ScratchPolicy policy;
      policy.max_files = 2;
      ScratchSession session(context, molecule.GetAllocator(), ".", "hf-test",
                             "scf", policy);
      const auto path = SaveSCFCheckpoint(session, interrupted);
      EXPECT_TRUE(path.View().ends_with(".chk"));
      auto method = make_method(molecule);
      method.WithBackend(GtoBackend::kLibcint);
      {
        const auto restart = LoadSCFCheckpoint(method, path.View());
        method.WithRestart(restart);
        EXPECT_THROW(RHF(molecule).WithRestart(restart), ArrayError);
        EXPECT_THROW(make_method(molecule).WithSpin(-1).WithRestart(restart),
                     ArrayError);
        auto changed = make_method(molecule);
        changed.WithRestart(restart).WithSpin(-1);
        EXPECT_THROW(changed.Run(), ArrayError);
      }
      // The method owns its initial density after the read object is destroyed.
      const auto resumed = method.Run();
      EXPECT_TRUE(resumed.Report().converged);
      EXPECT_GE(resumed.Report().exact_fock_calls, 3U);
      EXPECT_NEAR(resumed.Report().energy, uninterrupted.Report().energy,
                  1e-11);
      for (std::size_t h = 0; h < 2; ++h) {
        for (std::size_t p = 0; p < resumed.Frame().dimension; ++p) {
          for (std::size_t q = 0; q < resumed.Frame().dimension; ++q) {
            EXPECT_NEAR(resumed.Density(h).At({p, q}),
                        uninterrupted.Density(h).At({p, q}), 1e-8);
            EXPECT_NEAR(resumed.Fock(h).At({p, q}),
                        uninterrupted.Fock(h).At({p, q}), 1e-8);
          }
        }
      }
      const auto moved =
          Mole::Create().Atom("Li", 0, 0, .1).Bohr().Basis("sto-3g").Build();
      EXPECT_THROW(LoadSCFCheckpoint(make_method(moved), path.View()),
                   ArrayError);
      const auto smaller = Mole::Create()
                               .Atom("Li", 0, 0, 0)
                               .Bohr()
                               .Basis("sto-3g")
                               .MaxMemory(16)
                               .Build();
      EXPECT_NO_THROW(LoadSCFCheckpoint(make_method(smaller), path.View()));
      session.Remove(session.Register("scf.chk", ScratchUse::kCheckpoint));
      session.Finish(true);
    }
    context.Close();
    runtime.Shutdown();
  };
  check([](const Mole& mol) { return UHF(mol); }, "UHF");
  check([](const Mole& mol) { return ROHF(mol); }, "ROHF");
}
#endif

#ifdef AUTOQC_USE_LIBCINT
#ifdef AUTOQC_USE_MD
TEST(HF, MdPriorityMethodsMatchLibcintAndDefaultSelection) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Basis("sto-3g")
                            .MaxMemory(128)
                            .Build();
  const auto check = [&]<class Method, class Hamiltonian>(
                         std::type_identity<Method>, const Hamiltonian& model) {
    for (const auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      Method md(molecule), reference(molecule);
      reference.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
      md.WithBackend(GtoBackend::kMd).WithJK(algorithm);
      const auto run = [&](auto& method) {
        if constexpr (std::same_as<Method, DHF<>>) {
          return method.Run();
        } else {
          return method.Run(model);
        }
      };
      const auto expected = run(reference);
      const auto actual = run(md);
      ASSERT_TRUE(expected.Report().converged);
      ASSERT_TRUE(actual.Report().converged);
      EXPECT_NEAR(actual.Report().energy, expected.Report().energy, 1e-9);
      ASSERT_EQ(actual.Frame(), expected.Frame());
      for (std::size_t channel = 0; channel < actual.Channels(); ++channel) {
        const auto a = actual.Density(channel), b = expected.Density(channel);
        for (std::size_t i = 0; i < a.shape()[0]; ++i) {
          for (std::size_t j = 0; j < a.shape()[1]; ++j) {
            EXPECT_LE(std::abs(a.At({i, j}) - b.At({i, j})), 1e-7);
          }
        }
      }
    }
  };
  check(std::type_identity<RHF>{}, NonrelativisticOneBody{});
  check(std::type_identity<UHF>{}, NonrelativisticOneBody{});
  check(std::type_identity<GHF>{}, NonrelativisticOneBody{});
  check(std::type_identity<RHF>{}, SFX2C1e{});
  check(std::type_identity<UHF>{}, SFX2C1e{});
  check(std::type_identity<GHF>{}, SFX2C1e{});
  check(std::type_identity<DHF<>>{}, DiracHamiltonian{});
  check(std::type_identity<X2CHF>{}, X2CAMF{});
#if defined(AUTOQC_GTO_BACKEND) && AUTOQC_GTO_BACKEND == 1
  const auto automatic = RHF(molecule).Run();
  const auto explicit_md = RHF(molecule).WithBackend(GtoBackend::kMd).Run();
  EXPECT_NEAR(automatic.Report().energy, explicit_md.Report().energy, 1e-12);
  EXPECT_EQ(automatic.Identity(), explicit_md.Identity());
#endif
}
#endif

#endif

#ifdef AUTOQC_USE_LIBCINT

TEST(HF, MemberStabilityAndStableOPTUseLatestResultAndKeepOldSnapshots) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.5)
                       .Basis("sto-3g")
                       .Build();
  UHF method(mol);
  EXPECT_THROW(method.Stability(), ArrayError);
  SCFOptions scf;
  scf.max_cycles = 128;
  scf.energy_tolerance = 1e-12;
  scf.gradient_tolerance = scf.density_tolerance = 1e-9;
  const auto original =
      method.WithBackend(GtoBackend::kLibcint).WithOptions(scf).Run();
  ASSERT_TRUE(original.Report().converged);
  const auto saved = original.Density().At({0, 0});
  SCFStabilityOptions search;
  search.eigen.nroots = 5;
  const auto analysis = method.Stability(search);
  EXPECT_EQ(analysis.step.stability.eigen.converged_roots, 2U);
  EXPECT_EQ(analysis.step.stability.status, SCFStabilityStatus::kUnstable);
  EXPECT_TRUE(analysis.step.accepted);
  EXPECT_LT(analysis.step.energy, original.Report().energy);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            original.Density().StorageBegin());
  SCFStableOPTOptions limited;
  limited.max_cycles = 0;
  limited.stability = search;
  const auto exhausted = method.StableOPT(limited);
  EXPECT_EQ(exhausted.status, SCFStableOPTStatus::kIterationLimit);
  EXPECT_EQ(exhausted.cycles, 0U);
  EXPECT_EQ(exhausted.energy_evaluations, 0U);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            original.Density().StorageBegin());
  SCFStableOPTOptions multi;
  multi.stability = search;
  const auto optimized = method.StableOPT(multi);
  EXPECT_EQ(optimized.stability.eigen.converged_roots, 2U);
  EXPECT_EQ(optimized.status, SCFStableOPTStatus::kNoInstabilityFound);
  EXPECT_GT(optimized.cycles, 0U);
  EXPECT_LT(optimized.result.Report().energy, original.Report().energy - .1);
  EXPECT_TRUE(optimized.result.Report().converged);
  EXPECT_GT(optimized.exact_fock_calls, optimized.energy_evaluations);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            optimized.result.Density().StorageBegin());
  EXPECT_EQ(original.Density().At({0, 0}), saved);
  EXPECT_EQ(method.Stability().step.stability.status,
            SCFStabilityStatus::kNoInstabilityFound);
  method.WithSpin(2);
  EXPECT_THROW(method.Stability(), ArrayError);
  EXPECT_THROW(method.StableOPT(), ArrayError);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            optimized.result.Density().StorageBegin());
}

TEST(HF, ResultsSharePayloadAndOutliveMethodAndLaterRuns) {
  const auto retained = [] {
    const auto mol = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, .74)
                         .Basis("sto-3g")
                         .Build();
    RHF method(mol);
    EXPECT_THROW(method.LatestResult(), ArrayError);
    const auto first = method.WithBackend(GtoBackend::kLibcint).Run();
    EXPECT_EQ(first.Density().StorageBegin(),
              method.LatestResult().Density().StorageBegin());
    auto copy = first;
    EXPECT_EQ(copy.Coefficients().StorageBegin(),
              first.Coefficients().StorageBegin());
    const double saved = first.Density().At({0, 0});
    const auto next = method.RunWithOptimizer(SCFCIAH{});
    EXPECT_EQ(next.Density().StorageBegin(),
              method.LatestResult().Density().StorageBegin());
    EXPECT_NE(first.Density().StorageBegin(), next.Density().StorageBegin());
    EXPECT_EQ(first.Density().At({0, 0}), saved);
    EXPECT_NEAR(first.Report().energy, next.Report().energy, 1e-10);
    return copy;
  }();
  EXPECT_TRUE(retained.Report().converged);
  EXPECT_NEAR(retained.Report().energy, -1.1167593073964255, 1e-9);
  EXPECT_TRUE(std::isfinite(retained.Density().At({0, 0})));
  auto moved = retained;
  const auto pointer = moved.Density().StorageBegin();
  const auto destination = std::move(moved);
  EXPECT_EQ(destination.Density().StorageBegin(), pointer);
  EXPECT_EQ(destination.Frame(), retained.Frame());
}

TEST(HF, KDIISUsesTheSharedFiveMethodDriverWithoutDiagonalizingOrbitalSteps) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&](auto make, const Mole& mol, std::string_view name) {
    const auto reference = make(mol).WithBackend(GtoBackend::kLibcint).Run();
    ASSERT_TRUE(reference.Report().converged);
    for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
      SCFOptions controls;
      controls.max_cycles = 128;
      auto method = make(mol);
      method.WithBackend(GtoBackend::kLibcint)
          .WithJK(algorithm)
          .WithOptions(controls);
      const auto result = method.RunWithOptimizer(SCFKDIIS{});
      const auto& report = result.Report();
      EXPECT_TRUE(report.converged) << name;
      EXPECT_NEAR(report.energy, reference.Report().energy, 2e-9) << name;
      EXPECT_LE(report.gradient_norm, controls.gradient_tolerance);
      EXPECT_LE(report.orthogonality_error, 1e-10);
      EXPECT_GT(report.kdiis_steps, 0U) << name;
      EXPECT_GT(report.kdiis_extrapolations, 0U) << name;
      const auto groups = method.OrbitalGroup(method.Channels() - 1) + 1;
      EXPECT_LT(report.orbital_diagonalizations,
                groups * (report.iterations + 1))
          << name;
      EXPECT_EQ(result.Identity(), reference.Identity());
      EXPECT_EQ(result.Density().StorageBegin(),
                method.LatestResult().Density().StorageBegin());
      msg::println(
          "KDIIS method={} jk={} converged={} energy={:.15f} "
          "fock={} steps={} extrapolations={} diagonals={} limited={}",
          name, as<int>(algorithm), report.converged, report.energy,
          report.exact_fock_calls, report.kdiis_steps,
          report.kdiis_extrapolations, report.orbital_diagonalizations,
          report.kdiis_limited_steps);
    }
  };
  check([](const Mole& m) { return RHF(m); }, water, "RHF");
  check([](const Mole& m) { return UHF(m); }, li, "UHF");
  check([](const Mole& m) { return ROHF(m); }, li, "ROHF");
  check([](const Mole& m) { return GHF(m); }, li, "GHF");
  check([](const Mole& m) { return DHF(m); }, li, "DHF");
}

TEST(HF, CIAHUsesSharedDriverForAllFiveMethods) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&](const auto& prototype, std::string_view name) {
    using Method = std::remove_cvref_t<decltype(prototype)>;
    Method baseline(prototype.Molecule());
    const auto reference = baseline.WithBackend(GtoBackend::kLibcint).Run();
    ASSERT_TRUE(reference.Report().converged);
    if constexpr (!std::same_as<Method, RHF>) {
      SCFStabilityOptions external;
      external.channel = SCFStabilityChannel::kRHFSpinBreaking;
      EXPECT_THROW(baseline.Stability(external), ArrayError);
      EXPECT_EQ(baseline.LatestResult().Density().StorageBegin(),
                reference.Density().StorageBegin());
    }
    for (auto algorithm : {JKAlgorithm::kDirect, JKAlgorithm::kInCore}) {
      Method method(prototype.Molecule());
      method.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
      const auto result = method.RunWithOptimizer(SCFCIAH{});
      EXPECT_EQ(result.Density().StorageBegin(),
                method.LatestResult().Density().StorageBegin());
      EXPECT_TRUE(result.Report().converged) << name;
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9)
          << name;
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
      EXPECT_GT(result.Report().newton_steps, 0U) << name;
      EXPECT_GT(result.Report().ciah_keyframes, 0U);
      EXPECT_GE(result.Report().ciah_micro_steps,
                result.Report().ciah_keyframes);
      EXPECT_EQ(result.Identity(), reference.Identity());
      msg::println(
          "CIAH method={} jk={} converged={} energy={:.15f} macro={} micro={} "
          "keyframes={} hv={} reject={} fallback={}",
          name, as<int>(algorithm), result.Report().converged,
          result.Report().energy, result.Report().newton_steps,
          result.Report().ciah_micro_steps, result.Report().ciah_keyframes,
          result.Report().newton_hessian_calls, result.Report().newton_rejected,
          result.Report().newton_fallbacks);
    }
  };
  check(RHF(water), "RHF");
  check(UHF(li), "UHF");
  check(ROHF(li), "ROHF");
  check(GHF(li), "GHF");
  check(DHF(li), "DHF");
}

TEST(HF, NativeTRAHUsesOrdinaryFiveMethodEntryAndRestart) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto li = Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").Build();
  const auto check = [&](const auto& prototype, std::string_view name) {
    using Method = std::remove_cvref_t<decltype(prototype)>;
    using T = typename Method::Scalar;
    Method method(prototype.Molecule());
    method.WithBackend(GtoBackend::kLibcint);
    const auto reference = method.Run();
    ASSERT_TRUE(reference.Report().converged);
    SCFTRAH optimizer;
    for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
      Method current(prototype.Molecule());
      current.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
      const auto result = current.RunWithOptimizer(optimizer);
      ASSERT_TRUE(result.Report().converged)
          << name << " " << as<int>(algorithm);
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9);
      EXPECT_LE(result.Report().gradient_norm, 1e-7);
      EXPECT_LE(result.Report().orthogonality_error, 1e-9);
      EXPECT_EQ(result.Identity(), reference.Identity());
      EXPECT_GT(result.Report().newton_steps, 0U);
      EXPECT_GT(result.Report().trah_iterations, 0U);
      EXPECT_LE(result.Report().newton_hessian_calls,
                optimizer.options.max_hessian_calls);
      EXPECT_LE(result.Report().newton_trials,
                optimizer.options.max_fock_calls);
      std::array<DensityView<T>, 2> densities{};
      for (std::size_t h = 0; h < result.Channels(); ++h) {
        densities[h] = {result.Frame(), result.Density(h),
                        DensitySymmetry::kHermitian};
      }
      current.WithInitialDensity(std::span(densities).first(result.Channels()));
      const auto restarted = current.RunWithOptimizer(optimizer);
      EXPECT_TRUE(restarted.Report().converged);
      EXPECT_NEAR(restarted.Report().energy, reference.Report().energy, 1e-9);
      msg::println(
          "TRAH_ENTRY method={} jk={} energy={:.15f} steps={} trials={} "
          "rejected={} hv={} fallback={} radius={} ratio={}",
          name, as<int>(algorithm), result.Report().energy,
          result.Report().newton_steps, result.Report().newton_trials,
          result.Report().newton_rejected, result.Report().newton_hessian_calls,
          result.Report().newton_fallbacks, result.Report().trah_radius,
          result.Report().trah_ratio);
    }
  };
  check(RHF(water), "RHF");
  check(UHF(li), "UHF");
  check(ROHF(li), "ROHF");
  check(GHF(li), "GHF");
  check(DHF(li), "DHF");
  check(DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}>(li),
        "Gaunt");
  check(DHF<DiracOptions{.interaction = DiracInteraction::kBreit}>(li),
        "Breit");
  const auto scalar = RHF(water)
                          .WithBackend(GtoBackend::kLibcint)
                          .RunWithOptimizer(SCFTRAH{}, SFX2C1e{});
  const auto scalar_reference =
      RHF(water).WithBackend(GtoBackend::kLibcint).Run(SFX2C1e{});
  ASSERT_TRUE(scalar.Report().converged);
  EXPECT_NEAR(scalar.Report().energy, scalar_reference.Report().energy, 1e-9);
  EXPECT_GT(scalar.Report().newton_steps, 0U);
}

TEST(HF, SOSCFFiveMethodsMatchFreshConventionalSolutions) {
  const auto li =
      Mole::Create().Atom("Li", 0, 0, 0).Bohr().Basis("sto-3g").Build();
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g")
                         .Build();
  const auto check = [&](auto make, const Mole& mol) {
    const auto reference = make(mol).WithBackend(GtoBackend::kLibcint).Run();
    SCFOptions options;
    options.max_cycles = 128;
    SOSCFOptions soscf;
    soscf.start_gradient = .2;
    const auto result = make(mol)
                            .WithBackend(GtoBackend::kLibcint)
                            .WithOptions(options)
                            .WithSOSCF(soscf)
                            .Run();
    EXPECT_TRUE(result.Report().converged);
    EXPECT_GT(result.Report().soscf_steps, 0U);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 2e-9);
    EXPECT_LT(result.Report().gradient_norm, options.gradient_tolerance);
  };
  check([](const Mole& m) { return RHF(m); }, water);
  check([](const Mole& m) { return UHF(m); }, li);
  check([](const Mole& m) { return ROHF(m); }, li);
  check([](const Mole& m) { return GHF(m); }, li);
  check([](const Mole& m) { return DHF(m); }, li);
}
#endif

TEST(HF, AtomDefaultPreservesExplicitMinaoAndCoreGuesses) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.4)
                            .Bohr()
                            .Basis("sto-3g")
                            .Build();
  const GtoRequest request(GtoBackend::kLibcint, GtoOperator::kOverlap,
                           AoRepresentation::kSpherical);
  const auto density = MakeMinaoDensity(molecule, request);
  // Independent PySCF 2.14 ANO oracle with repository STO-3G version 1.
  const std::array expected{.924597042518861, .09577057885790186,
                            .09577057885790186, .9245970425188602};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(density.Span()[i], expected[i], 1e-12);
  }
  const auto frame = RHF::MakeFrame(molecule.View());
  const auto atomic = MakeInitialGuess<double>(molecule, frame, 1, request);
  const std::array atomic_expected{1., 0., 0., 1.};
  for (std::size_t i = 0; i < atomic_expected.size(); ++i) {
    EXPECT_NEAR(atomic.Span()[i], atomic_expected[i], 1e-12);
  }
  SCFOptions options;
  options.max_cycles = 1;
  const auto automatic = RHF(molecule)
                             .WithOptions(options)
                             .WithBackend(GtoBackend::kLibcint)
                             .Run();
  const auto atom = RHF(molecule)
                        .WithOptions(options)
                        .WithBackend(GtoBackend::kLibcint)
                        .WithInitialGuess(InitialGuessKind::kAtom)
                        .Run();
  const auto minao = RHF(molecule)
                         .WithOptions(options)
                         .WithBackend(GtoBackend::kLibcint)
                         .WithInitialGuess(InitialGuessKind::kMinao)
                         .Run();
  const auto core = RHF(molecule)
                        .WithOptions(options)
                        .WithBackend(GtoBackend::kLibcint)
                        .WithInitialGuess(InitialGuessKind::kCore)
                        .Run();
  EXPECT_EQ(automatic.Report().energy, atom.Report().energy);
  EXPECT_EQ(automatic.Report().exact_fock_calls,
            atom.Report().exact_fock_calls);
  EXPECT_NEAR(minao.Report().energy, atom.Report().energy, 1e-10);
  EXPECT_EQ(automatic.Report().exact_fock_calls, 2U);
  EXPECT_EQ(core.Report().exact_fock_calls, 1U);
  EXPECT_NEAR(automatic.Report().electrons, 2, 1e-12);
  double raw_electrons = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 2; ++j) {
      raw_electrons +=
          density.Span()[2 * i + j] * automatic.Overlap().At({j, i});
    }
  }
  EXPECT_NEAR(raw_electrons, 1.9754806574806678, 1e-12);
  const auto ghost =
      Mole::Create().GhostAtom("H", 0, 0, 0).Basis("sto-3g").Build();
  EXPECT_EQ(MakeMinaoDensity(ghost, request).Span()[0], 0);
  EXPECT_THROW(MakeMinaoDensity(ghost, request, -1.), ArrayError);
}

}  // namespace autoqc

namespace autoqc {
TEST(HF,
     X2CAMFMatchesIndependentMolecularMatricesAndPreservesOutputsOnFailure) {
  using C = std::complex<double>;
  // PySCF molecular X2C1e + separately compiled local C atomic SO2 oracle.
  const std::array<std::array<C, 4>, 6> expected{{
      {C{-27.404486881604292, -4.9303806576313238e-32},
       C{-8.7395875248257848, 0}, C{-8.739587524797086, 0},
       C{-0.016872376408576865, 0.040493703391641128}},
      {C{-27.402847909013953, -4.9303806576313238e-32},
       C{-8.739430892224517, 0}, C{-8.7394308921958181, 0},
       C{-0.016872376408576865, 0.040493703391641128}},
      {C{-27.40293481583441, -4.9303806576313238e-32},
       C{-8.7394533740332463, 0}, C{-8.7394533740045475, 0},
       C{-0.016872376408576865, 0.040493703391641128}},
      {C{-27.404487987115719, 6.018531076210112e-36}, C{-8.7395881916638203, 0},
       C{-9.3497098986697207, 5.5511151231257827e-17},
       C{-0.013718991214664633, 0.032925578923584851}},
      {C{-27.40284901452538, 6.018531076210112e-36}, C{-8.7394315590625524, 0},
       C{-9.3494563168609091, 5.5511151231257827e-17},
       C{-0.013718991214664633, 0.032925578923584851}},
      {C{-27.402935921345836, 6.018531076210112e-36}, C{-8.7394540408712817, 0},
       C{-9.3494932421001931, 5.5511151231257827e-17},
       C{-0.013718991214664633, 0.032925578923584851}},
  }};
  const std::array<std::array<std::size_t, 2>, 4> locations{
      {{0, 0}, {6, 6}, {26, 26}, {6, 25}}};
  auto basis = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nO S\n8 1\nO S\n1 1\nO P\n.8 1\nO D\n.6 1\nEND",
      "AMF matrix", SystemAllocator());
  auto different = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nO S\n12 1\nO S\n1.5 1\nO P\n1.1 1\nO D\n.7 1\nEND",
      "different AMF basis", SystemAllocator());
  auto contracted = BasisData::ParseNwchem(
      "BASIS SPHERICAL\nO S\n8 .85 0\n2 .2 -.1\n1 0 .9\nO P\n2 .25\n.8 .8\n"
      "O D\n.6 1\nEND",
      "contracted AMF basis", SystemAllocator());
  ASSERT_TRUE(basis);
  ASSERT_TRUE(different);
  ASSERT_TRUE(contracted);
  const std::array second{basis.Value().View(), different.Value().View(),
                          contracted.Value().View()};
  for (std::size_t variant = 0; variant < second.size(); ++variant) {
    const auto molecule = Mole::Create()
                              .Atom("O", 0, 0, 0)
                              .Atom("O", .3, -.2, 2.4)
                              .Bohr()
                              .Basis(basis.Value().View())
                              .BasisForAtom(1, second[variant])
                              .MaxMemory(64)
                              .Build();
    BudgetAllocator tracked(SystemAllocator(), 64'000'000);
    auto data = GtoAllocate<C>(tracked.GetAllocator(), 2UZ * 40 * 40);
    const NDArray<C, 2> s(data.Span().first(1600), {40, 40}),
        h(data.Span().subspan(1600), {40, 40});
    auto reference_data = GtoAllocate<C>(tracked.GetAllocator(), 3200);
    const auto live = tracked.Stats().live_bytes;
    Runtime runtime;
    ExecutionContext context(runtime);
    const auto resources = AcquireDefaultResources();
    const auto allocations = resources->Stats().allocations;
    GtoRequest request{GtoBackend::kLibcint, GtoOperator::kOverlap,
                       AoRepresentation::kSpinor};
    request.memory_mode = GtoMemoryMode::kAllowExternal;
    const auto check = [&]<DiracOptions physical>() {
      X2CAMF<physical, false> model;
      model.Into(molecule.View(), request, s, h, h, tracked.GetAllocator(),
                 context, 64'000'000);
      constexpr auto magnetic = as<std::size_t>(physical.interaction);
      // The separate SO2 oracle covers the first two bases. Check every
      // element against the full spinor ERI implementation for all three.
      if (3 * variant + magnetic < expected.size()) {
        for (std::size_t i = 0; i < locations.size(); ++i) {
          EXPECT_NEAR(std::abs(h.At({locations[i][0], locations[i][1]}) -
                               expected[3 * variant + magnetic][i]),
                      0., 1e-9);
        }
      }
      EXPECT_NO_THROW(SCFCheckHermitian(h.AsConst()));
      EXPECT_EQ(tracked.Stats().live_bytes, live);
      EXPECT_EQ(resources->Stats().allocations, allocations);
      const NDArray<C, 2> s_reference(reference_data.Span().first(1600),
                                      {40, 40}),
          h_reference(reference_data.Span().subspan(1600), {40, 40});
      model.atomic_algorithm = JKAlgorithm::kInCore;
      model.Into(molecule.View(), request, s_reference, h_reference,
                 h_reference, tracked.GetAllocator(), context, 64'000'000);
      for (std::size_t i = 0; i < data.Size(); ++i) {
        EXPECT_LE(std::abs(data.Span()[i] - reference_data.Span()[i]),
                  1e-9 + 1e-10 * std::abs(reference_data.Span()[i]));
      }
#ifdef AUTOQC_USE_MD
      model.atomic_algorithm = JKAlgorithm::kDirect;
      auto md = request;
      md.backend = GtoBackend::kMd;
      model.Into(molecule.View(), md, s, h, h, tracked.GetAllocator(), context,
                 64'000'000);
      for (std::size_t i = 0; i < data.Size(); ++i) {
        EXPECT_LE(std::abs(data.Span()[i] - reference_data.Span()[i]),
                  1e-9 + 1e-10 * std::abs(reference_data.Span()[i]));
      }
      EXPECT_EQ(tracked.Stats().live_bytes, live);
      EXPECT_EQ(resources->Stats().allocations, allocations);
#endif
    };
    check.template operator()<DiracOptions{}>();
    check.template
    operator()<DiracOptions{.interaction = DiracInteraction::kGaunt}>();
    check.template
    operator()<DiracOptions{.interaction = DiracInteraction::kBreit}>();
    X2CAMF<DiracOptions{.interaction = DiracInteraction::kBreit}, false> model;
    static_assert(decltype(model)::kOptions.interaction ==
                  DiracInteraction::kBreit);
    const auto identity = model.Identity(molecule.View().state_hash);
    model.atomic_algorithm = JKAlgorithm::kInCore;
    EXPECT_EQ(model.Identity(molecule.View().state_hash), identity);
    X2CAMF<DiracOptions{}, false> coulomb;
    EXPECT_NE(coulomb.Identity(molecule.View().state_hash), identity);
    FillInto(s, C{17});
    FillInto(h, C{17});
    EXPECT_THROW(model.Into(molecule.View(), request, s, s, h,
                            tracked.GetAllocator(), context, 64'000'000),
                 ArrayError);
    EXPECT_THROW(model.Into(molecule.View(), request, s, h, h,
                            tracked.GetAllocator(), context, 1),
                 ArrayError);
    model.atomic_options.max_cycles = 1;
    EXPECT_THROW(model.Into(molecule.View(), request, s, h, h,
                            tracked.GetAllocator(), context, 64'000'000),
                 ArrayError);
    EXPECT_TRUE(std::ranges::all_of(data.Span(),
                                    [](C value) { return value == C{17}; }));
    EXPECT_EQ(tracked.Stats().live_bytes, live);
    EXPECT_EQ(resources->Stats().allocations, allocations);
    context.Close();
    runtime.Shutdown();
  }
}
}  // namespace autoqc

#ifdef AUTOQC_USE_ZQUATEV
namespace autoqc {}  // namespace autoqc

#endif

namespace autoqc {}  // namespace autoqc

namespace autoqc {}  // namespace autoqc

namespace autoqc {}  // namespace autoqc
