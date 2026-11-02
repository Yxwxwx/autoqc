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

template <class Response>
struct OTRDeclaredResponseForTest {
  Response& response;
  SCFResponseKind kind;
  SCFResponseKind ResponseKind() const {
    return kind;
  }
  template <class... Args>
  void operator()(Args&&... args) const {
    response(std::forward<Args>(args)...);
  }
};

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
            c.At({i, j}) =
                reference.Coefficients().At({i, j}) *
                std::polar(1., .17 * static_cast<double>((j + 1) * (j + 2)));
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
        OTRDeclaredResponseForTest<std::remove_reference_t<decltype(response)>>
            declared{response, SCFResponseKind::kFixedPointJacobian};
        EXPECT_THROW(work.AnalyzeInto(physical, declared, mode), ArrayError);
        EXPECT_TRUE(
            std::ranges::all_of(output, [](double x) { return x == 17; }));
        declared.kind = SCFResponseKind::kApproximateHessian;
        const auto approximate = work.AnalyzeInto(physical, declared, mode);
        EXPECT_TRUE(approximate.stability.mode_valid);
        EXPECT_EQ(approximate.stability.status,
                  SCFStabilityStatus::kInconclusive);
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

TEST(OpenTrustRegion,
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
      const auto result = bound.RunWithOptimizer(SCFOpenTrustRegion(mol));
      ASSERT_TRUE(result.Report().converged);
      EXPECT_GT(result.Report().otr_calls, 0U);
      EXPECT_GT(result.Report().newton_steps, 0U);
      EXPECT_EQ(result.Identity(), reference.Identity());
      EXPECT_EQ(result.Frame(), reference.Frame());
      EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
      EXPECT_LT(result.Report().gradient_norm, 1e-7);
      EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
                result.Density().StorageBegin());
      const auto native = AnalyzeStability(
          backend, result, SCFStabilityOptions{}, bound.HamiltonianModel());
      const auto external = AnalyzeOpenTrustRegionStability(bound, result);
      EXPECT_EQ(external.backend_info, 0);
      EXPECT_EQ(external.stability.status, native.status);
      EXPECT_NEAR(external.stability.root.value, native.root.value, 1e-7);
      EXPECT_TRUE(external.stability.mode_valid);
      EXPECT_LE(external.stability.root.residual, 1e-8);
      auto& scalar = std::get<ScalarEnergy>(h.terms).value;
      scalar += 1;
      EXPECT_THROW(AnalyzeOpenTrustRegionStability(bound, result), ArrayError);
      scalar -= 1;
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
    EXPECT_THROW(bound.RunWithOptimizer(SCFOpenTrustRegion(other)), ArrayError);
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
  check.template operator()<ROHF>(nr);
  check.template operator()<GHF>(nr);
  const auto two = Hamiltonian{
      OneBody<ElectronSpecies, X2C1e<X2COneBodyOptions{.uncontract = false}>>{
          .7},
      SameSpeciesCoulomb<ElectronSpecies>{.8}, ScalarEnergy{.125}};
  check.template operator()<X2CHF>(two);
#ifdef AUTOQC_USE_ZQUATEV
  check.template operator()<KRHF>(two);
#endif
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
#ifdef AUTOQC_USE_ZQUATEV
    check.template operator()<KRHF>(h);
#endif
  };
  four.template operator()<DiracInteraction::kCoulomb>();
  four.template operator()<DiracInteraction::kGaunt>();
  four.template operator()<DiracInteraction::kBreit>();
}

TEST(OpenTrustRegion, BoundPhysicalResponsePreservesExternalNegativeMode) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 2.5)
                       .Basis("sto-3g", 1)
                       .MaxMemory(64)
                       .Build();
  RHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore);
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, NonrelativisticModel>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ScalarEnergy{-3.25}};
  const auto bound = Method<decltype(h), RhfWaveFunction>::Bind(h, backend);
  const auto result = bound.Run();
  ASSERT_TRUE(result.Report().converged);
  SCFOpenTrustRegionOptions options;
  options.channel = SCFStabilityChannel::kRHFSpinBreaking;
  const auto expected = AnalyzeStability(
      backend, result, options.PhysicalOptions(), bound.HamiltonianModel());
  const auto actual = AnalyzeOpenTrustRegionStability(bound, result, options);
  using Model = decltype(bound.HamiltonianModel());
  const auto explicit_types = AnalyzeOpenTrustRegionStability<RHF, Model>(
      backend, result, options, bound.HamiltonianModel());
  EXPECT_NEAR(explicit_types.stability.root.value, actual.stability.root.value,
              1e-7);
  EXPECT_EQ(actual.backend_info, 0);
  EXPECT_EQ(actual.stability.status, SCFStabilityStatus::kUnstable);
  EXPECT_LT(actual.stability.root.value, -.01);
  EXPECT_NEAR(actual.stability.root.value, expected.root.value, 1e-7);
  EXPECT_EQ(backend.LatestResult().Density().StorageBegin(),
            result.Density().StorageBegin());
  const auto before = mol.ResourceOwner()->AvailableBytes();
  EXPECT_THROW(bound.WithPhysicalResponse(
                   result, [](auto&, auto&&, std::size_t) {},
                   options.PhysicalOptions(), 0),
               ArrayError);
  EXPECT_EQ(mol.ResourceOwner()->AvailableBytes(), before);
}

}  // namespace autoqc

#if defined(AUTOQC_USE_ZQUATEV)
namespace autoqc {
using OTRGroupH =
    Hamiltonian<OneBody<ElectronSpecies, X2C1e<>>,
                SameSpeciesCoulomb<ElectronSpecies>, ClampedNucleiEnergy>;
template <PointGroup group, class TR = NoTimeReversalReduction>
using OTRGroupS =
    SymmetrySpec<DoublePointGroupTable<group>, NoSpinRestriction, TR>;
SCFOptions OTRGroupControls() {
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = options.density_tolerance = 1e-9;
  return options;
}
Mole OTRGroupMolecule(bool atom = false) {
  if (atom) {
    return Mole::Create()
        .Atom("Ne", 0, 0, 0)
        .Bohr()
        .Basis("6-31g", 1)
        .MaxMemory(96)
        .Build();
  }
  return Mole::Create()
      .Atom("O", 0, 0, 0)
      .Atom("H", 0, 1.43, 1.11)
      .Atom("H", 0, -1.43, 1.11)
      .Bohr()
      .Basis("sto-3g", 1)
      .MaxMemory(96)
      .Build();
}
template <class Bound>
void CheckOTRGroupRun(const Bound& bound,
                      const SCFResult<std::complex<double>>& reference) {
  const auto result =
      bound.RunWithOptimizer(SCFOpenTrustRegion(reference.Molecule()));
  msg::println(
      "OTRConvergence group={} rkb={} tr={} converged={} energy={:.15g} "
      "gradient={:.12g} cycles={} calls={} steps={} Hv={} fallback={}",
      unsigned(result.PointGroupState().Group()),
      result.Frame().layout == AOFrameLayout::kRkb,
      result.PointGroupState().RequiresTimeReversal(),
      result.Report().converged, result.Report().energy,
      result.Report().gradient_norm, result.Report().iterations,
      result.Report().otr_calls, result.Report().newton_steps,
      result.Report().newton_hessian_calls, result.Report().newton_fallbacks);
  ASSERT_TRUE(result.Report().converged);
  EXPECT_GT(result.Report().otr_calls, 0U);
  EXPECT_GT(result.Report().newton_steps, 0U);
  EXPECT_GT(result.Report().newton_hessian_calls, 0U);
  EXPECT_LT(result.Report().gradient_norm, 1e-7);
  EXPECT_NEAR(result.Report().energy, reference.Report().energy, 1e-10);
  const auto point = result.PointGroupState();
  point.ValidateOrbitals(
      result.Molecule(), [&](std::size_t) { return result.Coefficients(); },
      [&](std::size_t, std::size_t j) { return result.Occupations()[j]; },
      result.Molecule().GetAllocator(),
      result.Molecule().ResourceOwner()->AvailableBytes());
  point.ValidateEnergies(result.Energies().first(point.Rank()));
  double error = 0, squared = 0, norm = 0;
  for (std::size_t i = 0; i < result.Frame().dimension; ++i) {
    for (std::size_t j = 0; j < result.Frame().dimension; ++j) {
      for (auto values :
           {std::pair{result.Density().At({i, j}),
                      reference.Density().At({i, j})},
            std::pair{result.Fock().At({i, j}), reference.Fock().At({i, j})}}) {
        error = std::max(error, std::abs(values.first - values.second));
        squared += std::norm(values.first - values.second);
        norm += std::norm(values.second);
      }
    }
  }
  EXPECT_LT(error, 2e-7);
  EXPECT_LT(std::sqrt(squared / std::max(1., norm)), 1e-9);
  msg::println(
      "OTRGroup group={} rkb={} tr={} dE={:.12g} DF_abs={:.12g} "
      "DF_norm={:.12g} calls={} steps={} Hv={} fallback={} bytes={}",
      unsigned(point.Group()), result.Frame().layout == AOFrameLayout::kRkb,
      point.RequiresTimeReversal(),
      std::abs(result.Report().energy - reference.Report().energy), error,
      std::sqrt(squared / std::max(1., norm)), result.Report().otr_calls,
      result.Report().newton_steps, result.Report().newton_hessian_calls,
      result.Report().newton_fallbacks, result.Bytes());
}
TEST(OpenTrustRegion, DoubleGroupAllEightMolecularCharts) {
  const auto mol = OTRGroupMolecule(true);
  const auto check = [&]<PointGroup group>() {
    const auto physical = [&]<class H, class Backend>() {
      const H h;
      Backend backend(mol);
      backend.WithInitialGuess(InitialGuessKind::kCore)
          .WithOptions(OTRGroupControls());
      const auto reference =
          Method<const H, GhfWaveFunction>::Bind(h, backend).Run();
      const auto bound =
          Method<const H, GhfWaveFunction, OTRGroupS<group>>::Bind(h, backend);
      CheckOTRGroupRun(bound, reference);
      const auto paired =
          Method<const H, GhfWaveFunction,
                 OTRGroupS<group, RequireTimeReversal>>::Bind(h, backend);
      CheckOTRGroupRun(paired, reference);
    };
    physical.template operator()<OTRGroupH, X2CHF>();
    physical.template operator()<
        decltype(MakeDiracElectronicHamiltonian<DiracOptions{}>()), DHF<>>();
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kCi>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kCs>();
  check.template operator()<PointGroup::kD2>();
  check.template operator()<PointGroup::kC2v>();
  check.template operator()<PointGroup::kC2h>();
  check.template operator()<PointGroup::kD2h>();
}
TEST(OpenTrustRegion, DoubleGroupNativeKrAndPhysicalDiracInteractions) {
  const auto mol = OTRGroupMolecule();
  const OTRGroupH h;
  X2CHF backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(OTRGroupControls());
  const auto reference =
      Method<const OTRGroupH, GhfWaveFunction>::Bind(h, backend).Run();
  CheckOTRGroupRun(Method<const OTRGroupH, GhfWaveFunction,
                          OTRGroupS<PointGroup::kC2v>>::Bind(h, backend),
                   reference);
  CheckOTRGroupRun(
      Method<const OTRGroupH, GhfWaveFunction,
             OTRGroupS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                     backend),
      reference);
  KRHF kr(mol);
  kr.WithInitialGuess(InitialGuessKind::kCore).WithOptions(OTRGroupControls());
  CheckOTRGroupRun(
      Method<const OTRGroupH, KrWaveFunction,
             OTRGroupS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h, kr),
      reference);
  const auto dirac = [&]<DiracInteraction interaction>() {
    constexpr auto options = DiracOptions{.interaction = interaction};
    const auto h4 = MakeDiracElectronicHamiltonian<options>();
    using H = std::remove_cvref_t<decltype(h4)>;
    DHF<options> backend4(mol);
    backend4.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(OTRGroupControls());
    const auto dense =
        Method<const H, GhfWaveFunction>::Bind(h4, backend4).Run();
    CheckOTRGroupRun(
        Method<
            const H, GhfWaveFunction,
            OTRGroupS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h4,
                                                                    backend4),
        dense);
  };
  dirac.template operator()<DiracInteraction::kCoulomb>();
  dirac.template operator()<DiracInteraction::kGaunt>();
  dirac.template operator()<DiracInteraction::kBreit>();
}
TEST(OpenTrustRegion, DoubleGroupRealAndComplexCoordinateEncoding) {
  using C = std::complex<double>;
  using Real = SCFMultipletOrbitalChart<DoublePointGroupTable<PointGroup::kC2v>,
                                        RequireTimeReversal>;
  const std::array<double, 2> source{.2, -.4};
  std::array<double, 2> restored{};
  std::array<C, 2> values{};
  SCFOpenTrustRegionDecode<C, Real>(source, NDArray<C, 1>(values, {2}));
  SCFOpenTrustRegionEncode<C, Real>(NDArray<const C, 1>(values, {2}), restored);
  EXPECT_EQ(source, restored);
  EXPECT_EQ(values[1], C(-.4));
  values[1] = C(-.4, .01);
  EXPECT_THROW((SCFOpenTrustRegionEncode<C, Real>(
                   NDArray<const C, 1>(values, {2}), restored)),
               ArrayError);
  EXPECT_THROW((SCFOpenTrustRegionDecode<C, Real>(
                   source, NDArray<C, 1>(values, {2}), true)),
               ArrayError);
  std::array<double, 4> complex{.2, -.4, .1, .3}, roundtrip{};
  SCFOpenTrustRegionDecode<C>(complex, NDArray<C, 1>(values, {2}));
  SCFOpenTrustRegionEncode<C>(NDArray<const C, 1>(values, {2}), roundtrip);
  EXPECT_EQ(complex, roundtrip);
  std::array<C, 0> empty{};
  SCFOpenTrustRegionDecode<C, Real>({}, NDArray<C, 1>(empty, {0}));
  SCFOpenTrustRegionEncode<C, Real>(NDArray<const C, 1>(empty, {0}), {});
}
}  // namespace autoqc

namespace autoqc {
template <PointGroup group, class H, class Backend>
void CheckOTRGroupHessian(const Mole& mol) {
  using C = std::complex<double>;
  const H h;
  Backend backend(mol);
  backend.WithInitialGuess(InitialGuessKind::kCore)
      .WithOptions(OTRGroupControls());
  const auto bound =
      Method<const H, GhfWaveFunction,
             OTRGroupS<group, RequireTimeReversal>>::Bind(h, backend);
  const auto reference = bound.Run();
  ASSERT_TRUE(reference.Report().converged);
  WithSCFPhysicalResponse(
      bound, reference,
      [&](auto& physical, auto&& response, std::size_t available) {
        using Chart =
            typename std::remove_cvref_t<decltype(physical)>::OrbitalChart;
        if constexpr (!requires { physical.Chart(0).Storage(); }) {
          ADD_FAILURE() << "Expected the selected double-group response chart";
        } else {
          const auto n = physical.Coordinates();
          ASSERT_GT(n, 0U);
          constexpr bool real = kSCFRealCoordinates<Chart>;
          const auto dimension = n * (real ? 1 : 2);
          const auto allocator = mol.GetAllocator();
          auto vectors = AllocateSolverBuffer<C>(allocator, 3 * n);
          const NDArray<C, 1> x(vectors.Span().first(n), {n}),
              y(vectors.Span().subspan(n, n), {n}),
              mode(vectors.Span().subspan(2 * n, n), {n});
          auto matrices = AllocateSolverBuffer<double>(
              allocator, 2 * dimension * dimension + dimension);
          const NDArray<double, 2> matrix(
              matrices.Span().first(dimension * dimension),
              {dimension, dimension}),
              eigenvectors(matrices.Span().subspan(dimension * dimension,
                                                   dimension * dimension),
                           {dimension, dimension});
          const NDArray<double, 1> eigenvalues(matrices.Span().last(dimension),
                                               {dimension});
          for (std::size_t j = 0; j < dimension; ++j) {
            FillInto(x, C{});
            x.At({j % n}) = j < n ? C(1) : C(0, 1);
            physical.ApplyInto(x.AsConst(), y, response);
            for (std::size_t i = 0; i < n; ++i) {
              matrix.At({i, j}) = std::real(y.At({i}));
              if constexpr (!real) {
                matrix.At({n + i, j}) = std::imag(y.At({i}));
              } else {
                EXPECT_EQ(std::imag(y.At({i})), 0.);
              }
            }
          }
          for (std::size_t i = 0; i < dimension; ++i) {
            for (std::size_t j = 0; j < dimension; ++j) {
              EXPECT_NEAR(matrix.At({i, j}), matrix.At({j, i}), 1e-11);
            }
          }
          const auto needed = EighWorkspace<double>(dimension);
          auto scalar = AllocateSolverBuffer<double>(allocator, needed.scalar),
               real_work = AllocateSolverBuffer<double>(allocator, needed.real);
          auto integer = AllocateSolverBuffer<int>(allocator, needed.integer);
          ASSERT_EQ(
              EighInto(matrix.AsConst(), eigenvalues, eigenvectors,
                       LapackWorkspace<double>{scalar.Span(), real_work.Span(),
                                               integer.Span()}),
              0);
          BudgetAllocator tracked(allocator);
          SCFOpenTrustRegionWorkspace<C, Chart> work(n, tracked.GetAllocator(),
                                                     {}, available);
          EXPECT_EQ(work.Bytes(), sizeof(work) + tracked.Stats().live_bytes);
          const auto allocations = tracked.Stats().allocations;
          EXPECT_THROW((SCFOpenTrustRegionWorkspace<C, Chart>(
                           n, tracked.GetAllocator(), {},
                           work.Bytes() + work.ExternalBytes() - 1)),
                       ArrayError);
          EXPECT_EQ(tracked.Stats().allocations, allocations);
          const auto actual = work.AnalyzeInto(physical, response, mode);
          ASSERT_TRUE(actual.stability.mode_valid);
          EXPECT_EQ(actual.stability.domain.real_coordinates, dimension);
          EXPECT_NEAR(actual.stability.root.value, eigenvalues.At({0}), 1e-7);
          EXPECT_LE(actual.stability.root.residual, 1e-8);
          EXPECT_EQ(tracked.Stats().allocations, allocations);
          if constexpr (real) {
            for (auto value : mode.Storage()) {
              EXPECT_EQ(std::imag(value), 0.);
            }
            EXPECT_GT(eigenvalues.At({0}), 1e-3);
          }
          // Each hidden metadata region is checked before numerical output
          // writes.
          const auto regions = physical.Chart(0).Storage();
          std::size_t checked = 0;
          for (std::size_t i = 0; i + 1 < regions.size(); ++i) {
            const auto bytes = regions[i];
            if (bytes.size_bytes() >= sizeof(double)) {
              const NDArray<const double, 1> first(
                  std::span<const double>(
                      reinterpret_cast<const double*>(bytes.data()), 1),
                  {1});
              EXPECT_THROW(physical.ValidateStorage(first), ArrayError);
            }
            if (bytes.size_bytes() < n * sizeof(C)) {
              continue;
            }
            const auto pointer =
                reinterpret_cast<C*>(const_cast<std::byte*>(bytes.data()));
            const NDArray<C, 1> alias(std::span<C>(pointer, n), {n});
            auto saved =
                AllocateSolverBuffer<std::byte>(allocator, bytes.size_bytes());
            std::ranges::copy(bytes, saved.Span().begin());
            EXPECT_THROW(physical.GradientInto(alias), ArrayError);
            EXPECT_THROW(physical.ApplyInto(x.AsConst(), alias, response),
                         ArrayError);
            EXPECT_THROW(physical.ApplyInto(alias.AsConst(), y, response),
                         ArrayError);
            EXPECT_THROW(work.AnalyzeInto(physical, response, alias),
                         ArrayError);
            EXPECT_TRUE(std::ranges::equal(bytes, saved.Span()));
            ++checked;
          }
          EXPECT_GT(checked, 0U);
          const auto native = AnalyzeStability(bound, reference);
          const auto public_otr =
              AnalyzeOpenTrustRegionStability(bound, reference);
          EXPECT_EQ(public_otr.stability.domain.real_coordinates, dimension);
          EXPECT_EQ(public_otr.stability.status, native.status);
          EXPECT_NEAR(public_otr.stability.root.value, eigenvalues.At({0}),
                      1e-7);
          msg::println(
              "OTRHessian group={} rkb={} real={} coordinates={} dimension={} "
              "root_error={:.12g} residual={:.12g} controlled={} external={} "
              "metadata_regions={}",
              static_cast<unsigned>(group),
              reference.Frame().layout == AOFrameLayout::kRkb, real, n,
              dimension,
              std::abs(actual.stability.root.value - eigenvalues.At({0})),
              actual.stability.root.residual, work.Bytes(),
              work.ExternalBytes(), checked);
        }
      },
      {}, kMaxAllocation);
}
TEST(OpenTrustRegion, DoubleGroupPhysicalHessianAndFullMetadataOracle) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.7)
                       .Atom("H", 0, 0, .7)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<PointGroup group>() {
    CheckOTRGroupHessian<group, OTRGroupH, X2CHF>(mol);
    CheckOTRGroupHessian<
        group, decltype(MakeDiracElectronicHamiltonian<DiracOptions{}>()),
        DHF<>>(mol);
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kC2>();
  check.template operator()<PointGroup::kC2v>();
}
}  // namespace autoqc
namespace autoqc {
TEST(OpenTrustRegion, DoubleGroupEmptyRealTangentDoesNotCallForeignSolver) {
  const auto mol = Mole::Create()
                       .Atom("He", 0, 0, 0)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(64)
                       .Build();
  const OTRGroupH h;
  X2CHF backend(mol);
  const auto bound =
      Method<const OTRGroupH, GhfWaveFunction,
             OTRGroupS<PointGroup::kC2v, RequireTimeReversal>>::Bind(h,
                                                                     backend);
  const auto reference = bound.Run();
  ASSERT_TRUE(reference.Report().converged);
  const auto result = AnalyzeOpenTrustRegionStability(bound, reference);
  EXPECT_EQ(result.stability.domain.real_coordinates, 0U);
  EXPECT_FALSE(result.used_backend);
  EXPECT_EQ(result.stability.status, SCFStabilityStatus::kNoInstabilityFound);
}
}  // namespace autoqc

namespace autoqc {
TEST(OpenTrustRegion, DoubleGroupBeDIISReferenceHasPhysicalNegativeCurvature) {
  const auto mol = Mole::Create()
                       .Atom("Be", 0, 0, 0)
                       .Bohr()
                       .Basis("6-31g", 1)
                       .MaxMemory(96)
                       .Build();
  const auto check = [&]<class H, class Backend>() {
    const H h;
    Backend backend(mol);
    backend.WithInitialGuess(InitialGuessKind::kCore)
        .WithOptions(OTRGroupControls());
    const auto bound = Method<const H, GhfWaveFunction>::Bind(h, backend);
    const auto diis = bound.Run();
    const auto result = bound.RunWithOptimizer(SCFOpenTrustRegion(mol));
    const auto stable = AnalyzeStability(bound, diis);
    ASSERT_TRUE(diis.Report().converged);
    ASSERT_TRUE(result.Report().converged);
    EXPECT_LT(stable.root.value, -1e-3);
    EXPECT_LT(result.Report().energy, diis.Report().energy - 1e-4);
    EXPECT_LT(result.Report().gradient_norm, 1e-7);
    EXPECT_GT(result.Report().newton_steps, 0U);
    EXPECT_EQ(stable.status, SCFStabilityStatus::kUnstable);
    msg::println(
        "BeNoSym rkb={} converged={} dE={:.12g} gradient={:.12g} cycles={} "
        "calls={} steps={} Hv={} fallback={} DIISroot={:.12g}",
        result.Frame().layout == AOFrameLayout::kRkb, result.Report().converged,
        result.Report().energy - diis.Report().energy,
        result.Report().gradient_norm, result.Report().iterations,
        result.Report().otr_calls, result.Report().newton_steps,
        result.Report().newton_hessian_calls, result.Report().newton_fallbacks,
        stable.root.value);
  };
  check.template operator()<OTRGroupH, X2CHF>();
  check.template operator()<
      decltype(MakeDiracElectronicHamiltonian<DiracOptions{}>()), DHF<>>();
}
}  // namespace autoqc

namespace autoqc {
TEST(OpenTrustRegion, DoubleGroupRkbStationaryDensityGetsAFreshPhysicalCheck) {
  const auto mol = Mole::Create()
                       .Atom("Be", 0, 0, 0)
                       .Bohr()
                       .Basis("6-31g", 1)
                       .MaxMemory(96)
                       .Build();
  const auto h = MakeDiracElectronicHamiltonian<DiracOptions{}>();
  const auto check = [&]<PointGroup group>() {
    DHF<> backend(mol);
    backend.WithOptions(OTRGroupControls())
        .WithInitialGuess(InitialGuessKind::kCore);
    const auto bound =
        Method<decltype(h), GhfWaveFunction, OTRGroupS<group>>::Bind(h,
                                                                     backend);
    const auto result = bound.RunWithOptimizer(SCFOpenTrustRegion(mol));
    ASSERT_TRUE(result.Report().converged);
    EXPECT_LT(result.Report().gradient_norm, 1e-9);
    EXPECT_LE(result.Report().density_change, 1e-9);
    EXPECT_LE(std::abs(result.Report().energy_change), 1e-12);
    EXPECT_GT(result.Report().newton_steps, 0U);
    EXPECT_LT(result.Report().iterations, 64U);
    const auto n = result.Frame().dimension;
    auto values = AllocateSolverBuffer<std::complex<double>>(mol.GetAllocator(),
                                                             2 * n * n);
    const NDArray<std::complex<double>, 2> tmp(values.Span().first(n * n),
                                               {n, n}),
        fmo(values.Span().subspan(n * n), {n, n});
    MatmulInto(result.Coefficients().Adjoint(), result.Fock(), tmp);
    MatmulInto(tmp, result.Coefficients(), fmo);
    double canonical_error = 0;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        canonical_error = std::max(
            canonical_error,
            std::abs(fmo.At({i, j}) -
                     (i == j ? std::complex<double>(result.Energies()[i])
                             : std::complex<double>{})));
      }
    }
    EXPECT_LT(canonical_error, 1e-7);
    // Hold D fixed: an SCF restart can move along the atom's soft modes.
    const auto no_sym = Method<decltype(h), GhfWaveFunction>::Bind(h, backend);
    const auto released = no_sym.EmbedReference(bound, result);
    EXPECT_TRUE(std::ranges::equal(released.Density().Storage(),
                                   result.Density().Storage()));
    no_sym.WithResponse(released, [&](auto&& response, std::size_t) {
      response(released.Frame(),
               NDArray<const std::complex<double>, 3>(
                   released.Density().Storage(), {1, n, n}),
               NDArray<std::complex<double>, 3>(tmp.Storage(), {1, n, n}));
    });
    CopyInto(released.Hcore(), tmp, std::complex<double>(1),
             std::complex<double>(1));
    double error = 0, squared = 0, norm = 0,
           energy = NuclearRepulsion(mol.View());
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        const auto expected = tmp.At({i, j}), actual = result.Fock().At({i, j});
        error = std::max(error, std::abs(actual - expected));
        squared += std::norm(actual - expected);
        norm += std::norm(expected);
        energy += .5 * std::real(result.Density().At({j, i}) *
                                 (result.Hcore().At({i, j}) + expected));
      }
    }
    EXPECT_NEAR(energy, result.Report().energy, 1e-10);
    EXPECT_LT(error, 2e-7);
    EXPECT_LT(std::sqrt(squared / std::max(1., norm)), 1e-9);
    msg::println(
        "BeRkbFresh group={} cycles={} gradient={:.12g} dD={:.12g} dE={:.12g} "
        "steps={} calls={} canonical={:.12g} F_abs={:.12g} F_norm={:.12g} "
        "E_error={:.12g}",
        static_cast<unsigned>(group), result.Report().iterations,
        result.Report().gradient_norm, result.Report().density_change,
        result.Report().energy_change, result.Report().newton_steps,
        result.Report().exact_fock_calls, canonical_error, error,
        std::sqrt(squared / std::max(1., norm)),
        std::abs(energy - result.Report().energy));
  };
  check.template operator()<PointGroup::kC1>();
  check.template operator()<PointGroup::kC2>();
}
}  // namespace autoqc

namespace autoqc {
TEST(OpenTrustRegion, ResponseProtectsIndependentAndKramersMetadata) {
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, -.7)
                       .Atom("H", 0, 0, .7)
                       .Bohr()
                       .Basis("sto-3g", 1)
                       .MaxMemory(64)
                       .Build();
  const auto check = [&]<class Backend>(auto h) {
    Backend backend(mol);
    const auto bound =
        Method<decltype(h), typename Backend::WaveFunctionType>::Bind(h,
                                                                      backend);
    const auto reference = bound.Run();
    ASSERT_TRUE(reference.Report().converged);
    WithSCFPhysicalResponse(
        bound, reference,
        [&](auto& physical, auto&&, std::size_t) {
          using T = typename std::remove_cvref_t<decltype(physical)>::Scalar;
          const auto n = physical.Coordinates();
          ASSERT_GT(n, 0U);
          auto values = AllocateSolverBuffer<T>(mol.GetAllocator(), 2 * n);
          const NDArray<T, 1> x(values.Span().first(n), {n}),
              y(values.Span().subspan(n), {n});
          physical.GradientInto(x);
          for (const auto bytes : physical.Chart(0).Storage()) {
            const NDArray<const std::byte, 1> alias(bytes, {bytes.size()});
            EXPECT_THROW(physical.ValidateStorage(alias), ArrayError);
          }
          if constexpr (std::same_as<T, double>) {
            const auto bytes = physical.Chart(0).Storage()[0];
            ASSERT_GE(bytes.size(), n * sizeof(T));
            const NDArray<T, 1> alias(
                std::span<T>(
                    reinterpret_cast<T*>(const_cast<std::byte*>(bytes.data())),
                    n),
                {n});
            EXPECT_THROW(physical.GradientInto(alias), ArrayError);
          }
          physical.GradientInto(y);
          EXPECT_TRUE(std::ranges::equal(x.Storage(), y.Storage()));
        },
        {}, kMaxAllocation);
  };
  check.template operator()<RHF>(Hamiltonian{
      OneBody<ElectronSpecies, NonrelativisticModel>{},
      SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}});
  check.template operator()<KRHF>(OTRGroupH{});
}
}  // namespace autoqc
#endif
