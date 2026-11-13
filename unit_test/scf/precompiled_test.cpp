#if defined(AUTOQC_USE_MPI)
#include <mpi.h>
#endif

#include <string_view>

#include <gtest/gtest.h>

#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "scf/mean_field.hpp"
#include "scf/rhf.hpp"
#include "scf/uhf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {

static constexpr auto kHydrogen =
    Mole::Create().Atom("H", 0, 0, 0).Atom("H", 0, 0, .74).Basis("sto-3g");
static_assert(kHydrogen.NumAOs(AoRepresentation::kSpherical) == 2);
static_assert(kHydrogen.MaxMemory(64).NumAOs(AoRepresentation::kSpherical) ==
              2);

static RuntimeOptions PrecompiledTestRuntime() {
  RuntimeOptions options;
#if defined(AUTOQC_USE_MPI)
  options.use_mpi = true;
  options.topology = {2, 2, 256UZ * 1000 * 1000};
#endif
  return options;
}

TEST(PrecompiledSCF, DefaultEntriesAndUnlistedModelAgree) {
  const auto molecule = kHydrogen.MaxMemory(64).Build();
  RHF restricted(molecule);
  restricted.WithBackend(GtoBackend::kLibcint);
  const auto result = restricted.Run();
  ASSERT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().energy, -1.116759307396, 1e-9);
  // This model is not an explicit instance in the SDK provider.
  const auto custom = restricted.Run(DefaultElectronicModel<RhfWaveFunction>{});
  EXPECT_NEAR(result.Report().energy, custom.Report().energy, 1e-12);
  UHF unrestricted(molecule);
  unrestricted.WithBackend(GtoBackend::kLibcint);
  const auto open = unrestricted.Run();
  EXPECT_TRUE(open.Report().converged);
  EXPECT_NEAR(result.Report().energy, open.Report().energy, 1e-9);
  EXPECT_NEAR(result.Report().energy, -1.116759307396, 1e-9);
}

TEST(PrecompiledSCF, CollectiveEntriesPreserveLocalResults) {
  Runtime runtime(PrecompiledTestRuntime());
  ExecutionContext context(runtime);
  const auto molecule = kHydrogen.MaxMemory(64).Build();
  RHF restricted(molecule);
  restricted.WithBackend(GtoBackend::kLibcint);
  const auto result = restricted.Run(context);
  ASSERT_TRUE(result.Report().converged);
  EXPECT_NEAR(result.Report().energy, -1.116759307396, 1e-9);
  UHF unrestricted(molecule);
  unrestricted.WithBackend(GtoBackend::kLibcint);
  const auto open = unrestricted.Run(context);
  EXPECT_TRUE(open.Report().converged);
  EXPECT_NEAR(result.Report().energy, open.Report().energy, 1e-9);
  context.Close();
  runtime.Shutdown();
}

}  // namespace autoqc

int main(int argc, char** argv) try {
  autoqc::Runtime runtime(autoqc::PrecompiledTestRuntime(), &argc, &argv);
  ::testing::InitGoogleTest(&argc, argv);
  ::testing::GTEST_FLAG(catch_exceptions) = false;
  const int result = RUN_ALL_TESTS();
  runtime.Shutdown();
  return result;
} catch (...) {
  constexpr std::string_view message = "precompiled SCF test failed\n";
  const int code =
      autoqc::msg::write(stderr, message) == message.size() ? 3 : 4;
#if defined(AUTOQC_USE_MPI)
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized) {
    MPI_Abort(MPI_COMM_WORLD, code);
  }
#endif
  return code;
}
