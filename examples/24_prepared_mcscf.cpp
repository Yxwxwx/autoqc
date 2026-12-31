#include <exception>

#include "mcscf/mcscf.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/mole_builder.hpp"
#include "orbitals/prepared.hpp"
#include "scf/guess.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <filesystem>

#include "ci/dmrg.hpp"
#endif

// With Block2 enabled, pass a new DMRG scratch directory as the first argument.
namespace autoqc {
static void RunPreparedMCSCFExample([[maybe_unused]] int argc,
                                    [[maybe_unused]] char* argv[]) {
  constexpr auto mol_plan = Mole::Create()
                                .Atom("H", 0, 0, 0)
                                .Atom("H", 0, 0, 1.4)
                                .Bohr()
                                .Basis("sto-3g")
                                .MaxMemory(64)
                                .Prepare();
  const auto mol = mol_plan.Build();
  auto hf = RHF(mol);
  hf.WithInitialGuess(InitialGuessKind::kCore);
  const auto ref = hf.Run();
  const auto selected = AVAS(hf, ref, {"H 1s"}, {.canonicalize = false});
  const auto localized = PM(selected);
  Runtime runtime;
  ExecutionContext ctx(runtime);
  const auto targets = States(0);
  const CASSCF casscf(hf, localized);
  const auto exact = casscf.Run(ctx, targets);
  const STPCASSCF stp(hf, localized, FixedSz{});
  const auto det = stp.Run(ctx, targets);
  msg::println("STP-CASSCF (fixed Sz) {:.12f} Eh", det.energy);
  msg::println("CASSCF from localized orbitals {:.12f} Eh", exact.energy);
#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
  if (argc == 2) {
    ArrayRequire(std::filesystem::create_directories(argv[1]),
                 ArrayErrorCode::kLayout);
    constexpr DMRGOptions kOptions{.stack_bytes = 8UZ << 20,
                                   .bond_dimension = 16,
                                   .sweeps = 8,
                                   .energy_tolerance = 1e-11,
                                   .davidson_tolerance = 1e-12};
    DMRGSolver dmrg(argv[1], mol.GetAllocator(), mol.MaxMemoryBytes(), kOptions,
                    &ctx);
    const DMRGSCF dmrg_scf(hf, localized, dmrg);
    const auto result = dmrg_scf.Run(ctx, targets);
    msg::println("DMRG-SCF from localized orbitals {:.12f} Eh", result.energy);
  }
#endif
  ctx.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main(int argc, char** argv) try {
  const auto run = &autoqc::RunPreparedMCSCFExample;
  run(argc, argv);
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
