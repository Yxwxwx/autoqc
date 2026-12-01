#include "cc/cc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>

#include <gtest/gtest.h>

#include "cc/hierarchy_orbital.hpp"
#include "cc/iteration.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/iteration.hpp"
#include "scf/jk.hpp"
#include "scf/rhf.hpp"
#include "scf/uhf.hpp"
#include "utils/cast.hpp"
#include "utils/ndarray.hpp"
#include "utils/parallel.hpp"
#include "wick/reference.hpp"

namespace autoqc {

static constexpr GtoBackend CCTestBackend() {
#if defined(AUTOQC_USE_MD)
  return GtoBackend::kMd;
#else
  return GtoBackend::kLibcint;
#endif
}

static SCFOptions CCTestSCFOptions() {
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = 1e-10;
  options.density_tolerance = 1e-10;
  return options;
}

static auto RestrictedReference() {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, .74)
                            .Atom("H", .2, 0, 3.0)
                            .Atom("H", .4, .3, 3.8)
                            .Basis("sto-3g")
                            .MaxMemory(256)
                            .Build();
  RHF hf(molecule);
  hf.WithBackend(CCTestBackend()).WithOptions(CCTestSCFOptions());
  return CorrelatedReference(hf, hf.Run());
}

static auto UnrestrictedReference() {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.3)
                            .Atom("H", .2, .1, 3)
                            .Atom("H", .4, .3, 4.3)
                            .Basis("sto-3g")
                            .MaxMemory(256)
                            .Build();
  std::array<double, 16> alpha{}, beta{};
  for (std::size_t i = 0; i < 4; ++i) {
    (i % 2 ? beta : alpha)[5 * i] = 1.;
  }
  UHF hf(molecule);
  auto options = CCTestSCFOptions();
  options.max_cycles = 128;
  hf.WithBackend(CCTestBackend()).WithOptions(options);
  const std::array initial{
      DensityView<double>{hf.Frame(), NDArray<const double, 2>(alpha, {4, 4})},
      DensityView<double>{hf.Frame(), NDArray<const double, 2>(beta, {4, 4})}};
  hf.WithInitialDensity(initial);
  return CorrelatedReference(hf, hf.Run());
}

static CCSDOptions CCSDTTestOptions() {
  CCSDOptions options;
  options.energy_tolerance = 1e-12;
  options.residual_tolerance = 1e-10;
  options.max_iterations = 100;
  return options;
}

template <class Result>
static void CheckCCSDT(const Result& result, double expected) {
  EXPECT_TRUE(result.Converged());
  EXPECT_NEAR(result.TotalEnergy(), expected, 1e-9);
  EXPECT_LT(result.Report().residual_norm, 1e-10);
  EXPECT_EQ(result.Report().hot_controlled_allocations, 0U);
}

TEST(CCSDT, Restricted) {
  constexpr double kEnergy = -2.2609295985960833;
  const auto method = RCC<3>(RestrictedReference())
                          .WithBackend(CCTestBackend())
                          .WithOptions(CCSDTTestOptions());
  bool mpi = false;
#if defined(AUTOQC_USE_MPI)
  mpi = std::getenv("AUTOQC_CC_TEST_MPI") != nullptr;
#endif
  if (!mpi) {
    const auto result = method.Run();
    CheckCCSDT(result, kEnergy);
    EXPECT_TRUE(
        std::ranges::any_of(result.Amplitude(3).Storage(),
                            [](double x) { return std::abs(x) > 1e-6; }));
  }
  Runtime runtime({.use_mpi = mpi,
                   .topology = {.max_ranks_per_node = 2,
                                .node_threads = 2,
                                .node_memory_bytes = 512UZ << 20}});
  ExecutionContext context(runtime);
  EXPECT_EQ(context.Size(), mpi ? 2 : 1);
  {
    const auto result = method.Run(context);
    CheckCCSDT(result, kEnergy);
  }
  context.Close();
  runtime.Shutdown();
}

TEST(CCSDT, Unrestricted) {
  const auto reference = UnrestrictedReference();
  EXPECT_NEAR(reference.SCF().Report().energy, -1.9673795464529547, 1e-9);
  const auto result = UCC<3>(reference)
                          .WithBackend(CCTestBackend())
                          .WithOptions(CCSDTTestOptions())
                          .Run();
  CheckCCSDT(result, -2.0609995371286174);
  EXPECT_TRUE(std::ranges::any_of(result.Amplitude(3).Storage(),
                                  [](double x) { return std::abs(x) > 1e-6; }));
}

#if defined(AUTOQC_FINITE_KERNELS_COMPILE)
TEST(CCSDT, OrbitalOptimized) {
  const auto method =
      OO(RCC<3>(RestrictedReference()).WithBackend(CCTestBackend()))
          .WithGradientTolerance(1e-9);
  const auto fixed = method.WithMaxIterations(0);
  std::array<double, 4> point{};
  for (std::size_t i = 0; i < point.size(); ++i) {
    point[i] = .009 * std::sin(as<double>(i + 1));
  }
  const auto initial = fixed.Run(point);
  ASSERT_TRUE(initial.Report().output_valid);
  EXPECT_GT(initial.Report().gradient_norm, 1e-8);
  EXPECT_LT(initial.Report().adjoint_residual, 1e-11);
  const auto result = method.WithMaxIterations(1).Run(point);
  ASSERT_TRUE(result.Report().output_valid);
  EXPECT_EQ(result.Report().iterations, 1U);
  EXPECT_LE(result.TotalEnergy(), initial.TotalEnergy() + 1e-11);
  EXPECT_EQ(result.Report().hot_controlled_allocations, 0U);
}
#endif

}  // namespace autoqc
