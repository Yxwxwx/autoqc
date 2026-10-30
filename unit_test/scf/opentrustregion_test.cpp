#include "scf/opentrustregion.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "scf/dhf.hpp"
#include "scf/ghf.hpp"
#include "scf/rhf.hpp"
#include "scf/rohf.hpp"
#include "scf/uhf.hpp"
#include "scf/x2chf.hpp"
#if defined(AUTOQC_USE_ZQUATEV)
#include "scf/krhf.hpp"
#endif

namespace autoqc {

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

TEST(OpenTrustRegion, NegativeRootsAndExternalChannels) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.5)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  RHF rhf(mol);
  SCFOpenTrustRegionOptions spin;
  spin.channel = SCFStabilityChannel::kRHFSpinBreaking;
  const auto external = CompareOTRForTest(rhf, spin);
  EXPECT_EQ(external.stability.status, SCFStabilityStatus::kUnstable);
  EXPECT_LT(external.stability.root.value, -.1);
  UHF uhf(mol);
  const auto unrestricted = CompareOTRForTest(uhf, {});
  EXPECT_EQ(unrestricted.stability.status, SCFStabilityStatus::kUnstable);
  GHF ghf(mol);
  const auto generalized = CompareOTRForTest(ghf, {});
  EXPECT_EQ(generalized.stability.status, SCFStabilityStatus::kUnstable);
  ComplexRHF complex(mol);
  SCFOpenTrustRegionOptions imaginary;
  imaginary.channel = SCFStabilityChannel::kRHFRealToComplex;
  CompareOTRForTest(complex, imaginary);
}

static_assert(OpenTrustRegionCapabilities().lowest_roots == 1);
static_assert(OpenTrustRegionCapabilities().orbital_optimization);
static_assert(!OpenTrustRegionCapabilities().concurrent_calls);

TEST(OpenTrustRegion, EmbeddedUnrestrictedChannels) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  UHF source(mol);
  source.WithBackend(GtoBackend::kLibcint);
  const auto reference = source.Run();
  ASSERT_TRUE(reference.Report().converged);
  for (const auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    GHF target(mol);
    target.WithBackend(GtoBackend::kLibcint).WithJK(algorithm);
    const auto embedded = target.EmbedReference(source, reference);
    for (const auto channel : {SCFStabilityChannel::kUHFSpinMixing,
                               SCFStabilityChannel::kUHFRealToComplex}) {
      SCFOpenTrustRegionOptions options;
      options.channel = channel;
      const auto native =
          AnalyzeStability(target, embedded, options.PhysicalOptions());
      const auto actual =
          AnalyzeOpenTrustRegionStability(target, embedded, options);
      ASSERT_TRUE(actual.stability.mode_valid);
      EXPECT_EQ(actual.stability.channel, channel);
      EXPECT_NEAR(actual.stability.root.value, native.root.value, 1e-7);
      EXPECT_EQ(actual.stability.status, native.status);
    }
  }
}

TEST(OpenTrustRegion, ComplexGaugeAndDenseRealification) {
  using C = std::complex<double>;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  GHF method(mol);
  method.WithBackend(GtoBackend::kLibcint)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = method.Run();
  const auto native = AnalyzeStability(method, reference);
  WithSCFPhysicalResponse(
      method, reference,
      [&](auto& physical, auto&& response, std::size_t available) {
        std::array<C, 16> phased{};
        const NDArray<C, 2> c(phased, {4, 4});
        for (std::size_t i = 0; i < 4; ++i) {
          for (std::size_t j = 0; j < 4; ++j) {
            c.At({i, j}) = reference.Coefficients().At({i, j}) *
                           std::polar(1., .17 * double((j + 1) * (j + 2)));
          }
        }
        physical.Rebase(
            reference.Frame(), reference.Identity(), reference.Report().rank,
            [&](std::size_t) { return c.AsConst(); },
            [&](std::size_t) { return reference.Density(); },
            [&](std::size_t) { return reference.Fock(); },
            [&](std::size_t, std::size_t i) {
              return reference.Occupations()[i];
            });
        EXPECT_EQ(physical.Coordinates(), 4);
        ArrayRequire(physical.Coordinates() == 4, ArrayErrorCode::kShape);
        std::array<C, 4> input{}, output{}, mode{};
        const NDArray<C, 1> x(input, {4}), y(output, {4});
        std::array<double, 64> matrix{}, eigenvectors{};
        std::array<double, 8> eigenvalues{};
        const NDArray<double, 2> h(matrix, {8, 8});
        double mixed = 0;
        for (std::size_t column = 0; column < 8; ++column) {
          input.fill(C{});
          input[column % 4] = column < 4 ? C{1, 0} : C{0, 1};
          physical.ApplyInto(x.AsConst(), y, response);
          for (std::size_t row = 0; row < 4; ++row) {
            h.At({row, column}) = output[row].real();
            h.At({row + 4, column}) = output[row].imag();
            if (column >= 4) {
              mixed = std::max(mixed, std::abs(output[row].real()));
            }
          }
        }
        EXPECT_GT(mixed, 1e-3);
        for (std::size_t i = 0; i < 8; ++i) {
          for (std::size_t j = 0; j < 8; ++j) {
            EXPECT_NEAR(h.At({i, j}), h.At({j, i}), 1e-10);
          }
        }
        {
          const auto size = EighWorkspace<double>(8);
          auto scalar =
              AllocateSolverBuffer<double>(mol.GetAllocator(), size.scalar);
          auto real =
              AllocateSolverBuffer<double>(mol.GetAllocator(), size.real);
          auto integer =
              AllocateSolverBuffer<int>(mol.GetAllocator(), size.integer);
          EXPECT_EQ(EighInto(h.AsConst(), NDArray<double, 1>(eigenvalues, {8}),
                             NDArray<double, 2>(eigenvectors, {8, 8}),
                             LapackWorkspace<double>{scalar.Span(), real.Span(),
                                                     integer.Span()}),
                    0);
        }
        SCFOpenTrustRegionWorkspace<C> work(4, mol.GetAllocator(), {},
                                            available);
        const auto actual =
            work.AnalyzeInto(physical, response, NDArray<C, 1>(mode, {4}));
        EXPECT_TRUE(actual.stability.mode_valid);
        EXPECT_NEAR(actual.stability.root.value, eigenvalues[0], 1e-8);
        EXPECT_NEAR(actual.stability.root.value, native.root.value, 1e-8);
        return 0;
      },
      {}, kMaxAllocation);
}

TEST(OpenTrustRegion, ExceptionsBudgetsStridesAndRepeatedExecution) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g", 0)
                       .MaxMemory(64)
                       .Build();
  UHF method(mol);
  method.WithBackend(GtoBackend::kLibcint);
  const auto result = method.Run();
  WithSCFPhysicalResponse(
      method, result,
      [&](auto& physical, auto&& response, std::size_t) {
        const auto n = physical.Coordinates();
        EXPECT_EQ(n, 2);
        ArrayRequire(n == 2, ArrayErrorCode::kShape);
        BudgetAllocator tracked(mol.GetAllocator());
        SCFOpenTrustRegionOptions options;
        SCFOpenTrustRegionWorkspace<double> work(n, tracked.GetAllocator(),
                                                 options);
        const auto allocations = tracked.Stats().allocations;
        EXPECT_THROW((SCFOpenTrustRegionWorkspace<double>(
                         n, tracked.GetAllocator(), options,
                         work.Bytes() + work.ExternalBytes() - 1)),
                     ArrayError);
        EXPECT_EQ(tracked.Stats().allocations, allocations);
        std::array<double, 4> output{17, 17, 17, 17};
        const NDArray<double, 1> mode(output, {n}, {-1}, 2);
        const auto fail = [&](auto, auto, auto) {
          throw std::runtime_error("injected OTR HVP failure");
        };
        EXPECT_THROW(work.AnalyzeInto(physical, fail, mode),
                     std::runtime_error);
        EXPECT_TRUE(
            std::ranges::all_of(output, [](double x) { return x == 17; }));
        EXPECT_EQ(tracked.Stats().allocations, allocations);
        const auto first = work.AnalyzeInto(physical, response, mode);
        EXPECT_TRUE(first.stability.mode_valid);
        EXPECT_NEAR(output[1] * output[1] + output[2] * output[2], 1., 1e-12);
        const auto second = work.AnalyzeInto(physical, response, mode);
        EXPECT_NEAR(first.stability.root.value, second.stability.root.value,
                    1e-12);
        EXPECT_EQ(tracked.Stats().allocations, allocations);
        EXPECT_EQ(output[0], 17);
        EXPECT_EQ(output[3], 17);
        const NDArray<double, 1> alias(
            std::span(reinterpret_cast<double*>(&work), n), {n});
        EXPECT_THROW(work.AnalyzeInto(physical, response, alias), ArrayError);
        const NDArray<double, 1> broadcast(output, {n}, {0}, 1);
        EXPECT_THROW(work.AnalyzeInto(physical, response, broadcast),
                     ArrayError);
        const auto pairs = physical.Chart(0).Pairs();
        const auto saved_pair = pairs[0];
        const NDArray<double, 1> pair_alias(
            std::span(
                reinterpret_cast<double*>(
                    const_cast<std::array<std::size_t, 2>*>(pairs.data())),
                n),
            {n});
        EXPECT_THROW(work.AnalyzeInto(physical, response, pair_alias),
                     ArrayError);
        EXPECT_EQ(physical.Chart(0).Pairs()[0], saved_pair);
        SCFStabilityWorkspace<double> native(n, tracked.GetAllocator());
        const std::array<double, 2> initial{1, 0};
        EXPECT_THROW(native.AnalyzeInto(
                         physical, response,
                         NDArray<const double, 2>(initial, {n, 1}), pair_alias),
                     ArrayError);
        EXPECT_EQ(physical.Chart(0).Pairs()[0], saved_pair);
        options.max_hessian_calls = 1;
        SCFOpenTrustRegionWorkspace<double> limited(n, tracked.GetAllocator(),
                                                    options);
        output.fill(29);
        const auto stopped = limited.AnalyzeInto(physical, response, mode);
        EXPECT_FALSE(stopped.stability.mode_valid);
        EXPECT_EQ(stopped.stability.eigen.solve.status,
                  SolverStatus::kMatvecLimit);
        EXPECT_TRUE(
            std::ranges::all_of(output, [](double x) { return x == 29; }));
        return 0;
      },
      {}, kMaxAllocation);
}

TEST(OpenTrustRegion, EmptyTangentAndNonstationaryPoint) {
  const auto he = Mole::Create()
                      .Atom("He", 0, 0, 0)
                      .Basis("sto-3g", 0)
                      .MaxMemory(32)
                      .Build();
  RHF closed(he);
  closed.WithBackend(GtoBackend::kLibcint);
  const auto result = closed.Run();
  const auto empty = AnalyzeOpenTrustRegionStability(closed, result);
  EXPECT_FALSE(empty.used_backend);
  EXPECT_FALSE(empty.stability.mode_valid);
  EXPECT_EQ(empty.external_reserved_bytes, 0);
  EXPECT_EQ(empty.stability.status, SCFStabilityStatus::kNoInstabilityFound);

  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, .75, .58)
                         .Atom("H", 0, -.75, .58)
                         .Basis("sto-3g", 0)
                         .MaxMemory(32)
                         .Build();
  RHF method(water);
  SCFOptions options;
  options.max_cycles = 1;
  options.energy_tolerance = options.gradient_tolerance =
      options.density_tolerance = 1e-14;
  method.WithBackend(GtoBackend::kLibcint)
      .WithOptions(options)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto unfinished = method.Run();
  EXPECT_FALSE(unfinished.Report().converged);
  EXPECT_THROW(AnalyzeOpenTrustRegionStability(method, unfinished), ArrayError);
  SCFResponseWorkspace<double> physical(unfinished, method,
                                        water.GetAllocator());
  const auto n = physical.Coordinates();
  auto mode = AllocateSolverBuffer<double>(water.GetAllocator(), n);
  std::ranges::fill(mode.Span(), 13.);
  SCFOpenTrustRegionWorkspace<double> work(n, water.GetAllocator());
  const auto no_response = [&](auto, auto, auto) {
    ADD_FAILURE() << "Nonstationary point must not call HVP";
  };
  const auto diagnostic = work.AnalyzeInto(
      physical, no_response, NDArray<double, 1>(mode.Span(), {n}));
  EXPECT_FALSE(diagnostic.used_backend);
  EXPECT_EQ(diagnostic.stability.status, SCFStabilityStatus::kNotStationary);
  EXPECT_TRUE(
      std::ranges::all_of(mode.Span(), [](double x) { return x == 13; }));
}

TEST(OpenTrustRegion, InvalidOptionsIdentityAndThreadContext) {
  BudgetAllocator tracked(SystemAllocator());
  for (int kind = 0; kind < 8; ++kind) {
    SCFOpenTrustRegionOptions options;
    if (kind == 0) {
      options.residual_tolerance = 0;
    }
    if (kind == 1) {
      options.gradient_tolerance = std::numeric_limits<double>::quiet_NaN();
    }
    if (kind == 2) {
      options.max_iterations = 0;
    }
    if (kind == 3) {
      options.seed = -1;
    }
    if (kind == 4) {
      options.external_reserve_bytes = 0;
    }
    if (kind == 5) {
      options.max_iterations = std::numeric_limits<c_int>::max();
    }
    if (kind == 6) {
      options.max_hessian_calls = std::numeric_limits<c_int>::max();
    }
    if (kind == 7) {
      options.channel = static_cast<SCFStabilityChannel>(255);
    }
    EXPECT_THROW((SCFOpenTrustRegionWorkspace<double>(2, tracked.GetAllocator(),
                                                      options)),
                 ArrayError);
  }
  EXPECT_EQ(tracked.Stats().allocations, 0);
  EXPECT_THROW(
      (SCFOpenTrustRegionWorkspace<std::complex<double>>(
          std::numeric_limits<std::size_t>::max(), tracked.GetAllocator())),
      ArrayError);
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Basis("sto-3g", 0)
                       .MaxMemory(32)
                       .Build();
  const auto other = Mole::Create()
                         .Atom("H", 0, 0, 0)
                         .Atom("H", 0, 0, .8)
                         .Basis("sto-3g", 0)
                         .MaxMemory(32)
                         .Build();
  RHF method(mol), incompatible(other);
  method.WithBackend(GtoBackend::kLibcint);
  incompatible.WithBackend(GtoBackend::kLibcint);
  const auto result = method.Run();
  EXPECT_THROW(AnalyzeOpenTrustRegionStability(incompatible, result),
               ArrayError);
#if defined(_OPENMP)
  bool rejected = false;
#pragma omp parallel num_threads(1) shared(rejected)
  {
    try {
      (void)AnalyzeOpenTrustRegionStability(method, result);
    } catch (const ArrayError&) {
      rejected = true;
    }
  }
  EXPECT_TRUE(rejected);
#endif
}

template <class Method, class... H>
void CompareOTROptimizerForTest(Method& method, const H&... h) {
  SCFOptions controls;
  controls.energy_tolerance = 1e-11;
  controls.gradient_tolerance = controls.density_tolerance = 1e-8;
  method.WithBackend(GtoBackend::kLibcint)
      .WithOptions(controls)
      .WithInitialGuess(InitialGuessKind::kCore);
  const auto reference = method.Run(h...);
  ASSERT_TRUE(reference.Report().converged);
  const auto old_value = reference.Density().At({0, 0});
  for (auto algorithm : {JKAlgorithm::kInCore, JKAlgorithm::kDirect}) {
    method.WithJK(algorithm);
    const auto result =
        method.RunWithOptimizer(SCFOpenTrustRegion(method.Molecule()), h...);
    const auto& report = result.Report();
    EXPECT_TRUE(report.converged);
    EXPECT_GT(report.otr_calls, 0U);
    EXPECT_GT(report.newton_steps, 0U);
    EXPECT_GT(report.newton_hessian_calls, 0U);
    EXPECT_NEAR(report.energy, reference.Report().energy, 1e-8);
    EXPECT_LT(report.gradient_norm, 1e-7);
    EXPECT_LT(report.orthogonality_error, 1e-9);
    EXPECT_NEAR(report.electrons, method.Molecule().View().electrons, 1e-8);
    EXPECT_EQ(result.Identity(), reference.Identity());
    EXPECT_EQ(reference.Density().At({0, 0}), old_value);
    EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
              result.Density().StorageBegin());
    msg::println("OTR optimizer E={:.14f} steps={} HVP={} fallback={} code={}",
                 report.energy, report.newton_steps,
                 report.newton_hessian_calls, report.newton_fallbacks,
                 report.otr_backend_info);
  }
}

TEST(OpenTrustRegion, OptimizerPhysicalMethodsAndDiracInteractions) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, .74)
                       .Atom("H", .8, .1, .2)
                       .Charge(1)
                       .Basis("sto-3g", 0)
                       .MaxMemory(128)
                       .Build();
  RHF rhf(mol);
  CompareOTROptimizerForTest(rhf);
  UHF uhf(mol);
  CompareOTROptimizerForTest(uhf);
  ROHF rohf(mol);
  CompareOTROptimizerForTest(rohf);
  GHF ghf(mol);
  CompareOTROptimizerForTest(ghf);
  X2CHF two(mol);
  CompareOTROptimizerForTest(two,
                             X2C1e<X2COneBodyOptions{.uncontract = false}>{});
  DHF<> four(mol);
  CompareOTROptimizerForTest(four);
  DHF<DiracOptions{.interaction = DiracInteraction::kGaunt}> gaunt(mol);
  CompareOTROptimizerForTest(gaunt);
  DHF<DiracOptions{.interaction = DiracInteraction::kBreit}> breit(mol);
  CompareOTROptimizerForTest(breit);
#if defined(AUTOQC_USE_ZQUATEV)
  KRHF kr(mol);
  CompareOTROptimizerForTest(kr,
                             X2C1e<X2COneBodyOptions{.uncontract = false}>{});
  CompareOTROptimizerForTest(kr, DiracHamiltonian<>{});
#endif
}

TEST(OpenTrustRegion, OptimizerOpenShellAndWater) {
  const auto water = Mole::Create()
                         .Atom("O", 0, 0, 0)
                         .Atom("H", 0, -.757, .587)
                         .Atom("H", 0, .757, .587)
                         .Basis("sto-3g", 0)
                         .MaxMemory(128)
                         .Build();
  RHF rhf(water);
  CompareOTROptimizerForTest(rhf);
  const auto li = Mole::Create()
                      .Atom("Li", 0, 0, 0)
                      .Atom("H", 0, 0, 1.5)
                      .Charge(1)
                      .Basis("sto-3g", 0)
                      .MaxMemory(128)
                      .Build();
  UHF uhf(li);
  uhf.WithSpin(1);
  CompareOTROptimizerForTest(uhf);
  ROHF rohf(li);
  rohf.WithSpin(1);
  CompareOTROptimizerForTest(rohf);
}

TEST(OpenTrustRegion, OptimizerBudgetFallbackAndResourcePreflight) {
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
  for (bool fock_limit : {false, true}) {
    SCFOpenTrustRegionOptimizerOptions options;
    if (fock_limit) {
      options.max_fock_calls = 1;
    } else {
      options.max_hessian_calls = 1;
    }
    const auto result =
        method.RunWithOptimizer(SCFOpenTrustRegion(mol, options));
    EXPECT_TRUE(result.Report().converged);
    EXPECT_EQ(result.Report().otr_calls, 1U);
    EXPECT_GT(result.Report().newton_fallbacks, 0U);
    EXPECT_LE(result.Report().newton_hessian_calls, options.max_hessian_calls);
    EXPECT_LE(result.Report().newton_trials, options.max_fock_calls);
    EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-9);
  }
  auto too_large = SCFOpenTrustRegionOptimizerOptions{};
  too_large.external_reserve_bytes = mol.MaxMemoryBytes();
  const auto latest = method.LatestResult();
  EXPECT_THROW(method.RunWithOptimizer(SCFOpenTrustRegion(mol, too_large)),
               ArrayError);
  EXPECT_EQ(method.LatestResult().Density().StorageBegin(),
            latest.Density().StorageBegin());
  auto invalid = SCFOpenTrustRegionOptimizerOptions{};
  invalid.max_steps = std::numeric_limits<c_int>::max();
  EXPECT_THROW((SCFOpenTrustRegion(mol, invalid)), ArrayError);
  invalid = {};
  invalid.trust_radius = 0;
  EXPECT_THROW((SCFOpenTrustRegion(mol, invalid)), ArrayError);
  SCFOptions damped;
  damped.fock_damping = .1;
  method.WithOptions(damped);
  EXPECT_THROW(method.RunWithOptimizer(SCFOpenTrustRegion(mol)), ArrayError);
}

TEST(OpenTrustRegion, OptimizerCallbacksRestoreAndDoNotAllocate) {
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
    SCFOpenTrustRegionOptimizerWorkspace<double> work(
        state.frame, reference.Identity(), 2, 1,
        [&](std::size_t, std::size_t i) { return occ[i]; }, method,
        tracked.GetAllocator());
    EXPECT_EQ(work.ControlledBytes(),
              sizeof(work) + tracked.Stats().live_bytes - before);
    EXPECT_EQ(work.Bytes(), work.ControlledBytes() + work.ExternalBytes());
    work.Validate(problem, state, method, SCFOptions{});
    const auto allocations = tracked.Stats().allocations;
    for (int stage = 0; stage < 4; ++stage) {
      work.Reset();
      SCFReport report;
      report.energy = initial_energy;
      report.gradient_norm = 1;
      EXPECT_THROW(work.TryStep(
                       state, std::span(effective), 2, method,
                       [&](auto current, std::span<double> out) {
                         build(current, out);
                         if (stage == 1) {
                           throw 42;
                         }
                       },
                       [&](std::size_t h) {
                         density(h);
                         if (stage == 0) {
                           throw 42;
                         }
                       },
                       [&] {
                         if (stage == 2) {
                           throw 42;
                         }
                         return energy();
                       },
                       report, 1e-8,
                       [&](auto frame, auto d, auto f) {
                         if (stage == 3) {
                           throw 42;
                         }
                         potential(frame, d, f);
                       }),
                   int);
      EXPECT_EQ(data, saved);
      EXPECT_EQ(effective, saved_effective);
      EXPECT_EQ(report.newton_steps, 0U);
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
    EXPECT_EQ(report.otr_calls, 0U);
    for (int repeat = 0; repeat < 2; ++repeat) {
      work.Reset();
      data = saved;
      effective = saved_effective;
      report = {};
      report.energy = initial_energy;
      report.gradient_norm = 1;
      EXPECT_TRUE(work.TryStep(state, std::span(effective), 2, method, build,
                               density, energy, report, 1e-8, potential));
      EXPECT_GT(report.newton_steps, 0U);
      EXPECT_LT(energy(), initial_energy);
      EXPECT_NEAR(energy(), reference.Report().energy, 1e-10);
      EXPECT_EQ(tracked.Stats().allocations, allocations);
    }
    return 0;
  });
}

}  // namespace autoqc
