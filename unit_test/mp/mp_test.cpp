#include "mp/mp.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>

#include <gtest/gtest.h>

#include "df.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mp/series.hpp"
#include "mp/series_orbital.hpp"
#include "scf/iteration.hpp"
#include "scf/rhf.hpp"
#include "scf/uhf.hpp"
#include "utils/cast.hpp"
#include "utils/parallel.hpp"
#include "utils/solver.hpp"
#include "wick/reference.hpp"

namespace autoqc {

static constexpr GtoBackend MPTestBackend() {
#if defined(AUTOQC_USE_MD)
  return GtoBackend::kMd;
#else
  return GtoBackend::kLibcint;
#endif
}

static SCFOptions MPTestSCFOptions() {
  SCFOptions options;
  options.energy_tolerance = 1e-12;
  options.gradient_tolerance = 1e-10;
  options.density_tolerance = 1e-10;
  return options;
}

static auto LithiumReference() {
  const auto molecule =
      Mole::Create().Atom("Li", 0, 0, 0).Basis("sto-3g").MaxMemory(256).Build();
  UHF hf(molecule);
  hf.WithSpin(1).WithBackend(MPTestBackend()).WithOptions(MPTestSCFOptions());
  return CorrelatedReference(hf, hf.Run());
}

template <class Result>
static void CheckMP4Corrections(const Result& result,
                                const std::array<double, 3>& expected) {
  // Reference coefficients from the independent determinant RS recurrence.
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(result.Corrections()[i + 2], expected[i], 1e-11);
  }
}

TEST(MP4, Restricted) {
  const auto molecule = Mole::Create()
                            .Atom("H", 0, 0, 0)
                            .Atom("H", 0, 0, 1.1)
                            .Basis("sto-3g")
                            .MaxMemory(256)
                            .Build();
  const auto check = [](const Mole& mol) {
    RHF hf(mol);
    hf.WithBackend(MPTestBackend()).WithOptions(MPTestSCFOptions());
    const auto result = RMP<4>(CorrelatedReference(hf, hf.Run())).Run();
    CheckMP4Corrections(result, {-.02426757813065712, -.011069032774670888,
                                 -.004702806695110837});
  };
  check(molecule);
  DF fit(molecule);
  check(fit.BuildCD(1e-11).Molecule());
}

TEST(MP4, Unrestricted) {
  const auto reference = LithiumReference();
  const auto method = UMP<4>(reference).WithBackend(MPTestBackend());
  const std::array expected{-.0002564092536679022, -.00004212596045048714,
                            -.00000954877786347005};
  bool mpi = false;
#if defined(AUTOQC_USE_MPI)
  mpi = std::getenv("AUTOQC_MP_TEST_MPI") != nullptr;
#endif
  if (!mpi) {
    CheckMP4Corrections(method.Run(), expected);
  }
  Runtime runtime({.use_mpi = mpi,
                   .topology = {.max_ranks_per_node = 2,
                                .node_threads = 2,
                                .node_memory_bytes = 512UZ << 20}});
  ExecutionContext context(runtime);
  EXPECT_EQ(context.Size(), mpi ? 2 : 1);
  {
    const auto result = method.Run(context);
    EXPECT_TRUE(result.Converged());
    CheckMP4Corrections(result, expected);
    DF fit(reference.SCF().Molecule());
    UHF hf(fit.BuildCD(1e-11).Molecule());
    hf.WithSpin(1).WithBackend(MPTestBackend()).WithOptions(MPTestSCFOptions());
    const auto fitted = UMP<4>(CorrelatedReference(hf, hf.Run()));
    if (!mpi) {
      CheckMP4Corrections(fitted.Run(), expected);
    }
    CheckMP4Corrections(fitted.Run(context), expected);
  }
  context.Close();
  runtime.Shutdown();
}

#if defined(AUTOQC_FINITE_KERNELS_COMPILE)
TEST(MP4, OrbitalOptimized) {
  const auto reference = LithiumReference();
  const auto method = OO(UMP<4>(reference).WithBackend(MPTestBackend()));
  const auto zero = method.WithMaxIterations(0);
  const auto base = zero.Run();
  ASSERT_TRUE(base.Report().output_valid);
  EXPECT_NEAR(base.TotalEnergy(), -7.3158340895473915, 1e-10);
  const auto count = base.Coordinates(0).Size() + base.Coordinates(1).Size();
  auto point = AllocateSolverBuffer<double>(
      reference.SCF().Molecule().GetAllocator(), count);
  for (std::size_t i = 0; i < count; ++i) {
    point.Span()[i] = .005 * std::sin(as<double>(i + 1));
  }
  const auto initial = zero.Run(point.Span());
  ASSERT_TRUE(initial.Report().output_valid);
  EXPECT_GT(initial.Report().gradient_norm, 1e-6);
  const auto optimized = method.WithMaxIterations(120).Run(point.Span());
  ASSERT_TRUE(optimized.Report().output_valid);
  EXPECT_TRUE(optimized.Converged());
  EXPECT_NEAR(optimized.TotalEnergy(), -7.315835062549822, 1e-9);
  EXPECT_LT(optimized.TotalEnergy(), initial.TotalEnergy());
  EXPECT_LT(optimized.Report().gradient_norm, 1e-6);
  EXPECT_EQ(optimized.Report().hot_controlled_allocations, 0U);
}
#endif

}  // namespace autoqc
