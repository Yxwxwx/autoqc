#include "mcscf/mcscf.hpp"
#include "mol/mole_builder.hpp"
#include "orbitals/prepared.hpp"
#include "scf/rhf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"

#if defined(AUTOQC_USE_BLOCK2) && AUTOQC_USE_BLOCK2
#include <filesystem>

#include "ci/dmrg.hpp"
#endif

// With Block2 enabled, pass a new DMRG scratch directory as the first argument.
int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
  using namespace autoqc;
  const auto mol = Mole::Create()
                       .Atom("H", 0, 0, 0)
                       .Atom("H", 0, 0, 1.4)
                       .Bohr()
                       .Basis("sto-3g")
                       .MaxMemory(64)
                       .Build();
  auto hf = RHF(mol);
  hf.WithInitialGuess(InitialGuessKind::kCore);
  const auto ref = hf.Run();
  const auto selected = AVAS(hf, ref, {"H 1s"}, {.canonicalize = false});
  const auto localized = PM(selected);
  const MCSCFOrbitals partition{localized.ActiveOrbitals(),
                                localized.InactiveOrbitals()};
  Runtime runtime;
  ExecutionContext ctx(runtime);
  const auto targets = States(0);
  const MCSCF casscf(hf, ref, partition, MCSCFSTP<>{});
  const auto exact = casscf.WithInitialOrbitals(localized).Run(ctx, targets);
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
    const MCSCF dmrg_scf(hf, ref, partition, MCSCFDMRG{dmrg});
    const auto result =
        dmrg_scf.WithInitialOrbitals(localized).Run(ctx, targets);
    msg::println("DMRG-SCF from localized orbitals {:.12f} Eh", result.energy);
  }
#endif
  ctx.Close();
  runtime.Shutdown();
}
