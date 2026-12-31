// Two-component X2C1e DMRG-SCF with a native complex SGF reference.
#include <array>
#include <complex>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>

#include "caspt2/caspt2.hpp"
#include "ci/dmrg.hpp"
#include "hamiltonian.hpp"
#include "ic/dmrg_reference.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "mrci/mrci.hpp"
#include "nevpt2/nevpt2.hpp"
#include "nevpt2/plan.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunMRSpinorDMRGExample() {
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_DMRG_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 4,
                                  .node_threads = 8,
                                  .node_memory_bytes = 4UZ << 30}});
  ExecutionContext context(runtime);
  constexpr auto mol_plan = Mole::Create()
                                .Atom("H", 0., 0., -.45)
                                .Atom("H", 0., 0., .45)
                                .Angstrom()
                                .Basis("6-31g")
                                .MaxMemory(512)
                                .Prepare();
  const auto mol = mol_plan.Build();
  const auto h =
      Hamiltonian{OneBody<ElectronSpecies, X2C1e<>>{},
                  SameSpeciesCoulomb<ElectronSpecies>{}, ClampedNucleiEnergy{}};
  X2CHF x2c(mol);
  x2c.WithBackend(GtoBackend::kLibcint);
  const auto hf = Method<decltype(h), GhfWaveFunction>::Bind(h, x2c);
  const auto scf = hf.Run(context);

  const auto* work_directory = std::getenv("AUTOQC_DMRG_SCRATCH");
  context.Require(work_directory && work_directory[0] != '\0',
                  ArrayErrorCode::kLayout);
  const std::filesystem::path scratch(work_directory);
  const auto shared = scratch / "mps";
  const auto local = scratch / std::to_string(context.Rank());
  context.Validate([&] {
    if (context.Rank() == 0) {
      ArrayRequire(std::filesystem::create_directory(scratch));
      std::filesystem::create_directory(shared);
    }
  });
  context.Validate([&] { std::filesystem::create_directory(local); });

  {
    const auto shared_path = shared.string();
    const auto local_path = local.string();
    constexpr std::array<block2::ubond_t, 4> bonds{16, 16, 16, 16};
    constexpr std::array noises{0., 0., 0., 0.};
    DMRGSolver<block2::ElemOpTypes::SGF, std::complex<double>> solver(
        local_path, mol.GetAllocator(), mol.MaxMemoryBytes(),
        {.stack_bytes = 32UZ << 20,
         .bond_dimension = 16,
         .sweeps = 4,
         .bond_dimensions = bonds,
         .noises = noises,
         .two_site_only = true,
         .mps_directory = shared_path},
        &context);

    constexpr std::array active{0UZ, 1UZ, 2UZ, 3UZ};
    const DMRGSCF dmrg(hf, scf, MCSCFOrbitals{active}, solver);
    const auto cas = dmrg.Run(context, States(Root(0, 0)), MCSCFAlgorithm::kWMK,
                              {.integrals = GtoBackend::kLibcint});
    const auto ref = DMRGReference(solver, cas);
    const auto nevpt2 = NEVPT2(hf, ref).Run(
        context, {.contraction = NEVPT2Contraction::kFIC,
                  .integral_backend = GtoBackend::kLibcint});
    const auto caspt2 = CASPT2(hf, ref).Run(
        context, {.full_fock = true, .integral_backend = GtoBackend::kLibcint});
    const auto mrci =
        MRCI(hf, ref).Run(context, {.integral_backend = GtoBackend::kLibcint});
    if (context.Rank() == 0) {
      msg::println("DMRG-SCF   {:.12f} Eh", cas.energy);
      msg::println("FIC-NEVPT2 {:.12f} Eh", nevpt2.e_total);
      msg::println("SS-CASPT2  {:.12f} Eh", caspt2.e_total);
      msg::println("FIC-MRCISD {:.12f} Eh  (+Q {:.12f} Eh)", mrci.e_variational,
                   mrci.e_plus_q);
    }
  }

  context.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  const auto run = &autoqc::RunMRSpinorDMRGExample;
  run();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
