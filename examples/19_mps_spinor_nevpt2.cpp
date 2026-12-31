// X2C1e complex-spinor hybrid MPS-NEVPT2 on an accepted water DMRG-SCF
// reference.
#include <array>
#include <complex>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>

#include "ci/dmrg.hpp"
#include "hamiltonian.hpp"
#include "ic/dmrg_reference.hpp"
#include "ic/spaces.hpp"
#include "mcscf/mcscf.hpp"
#include "mcscf/orbital.hpp"
#include "mcscf/states.hpp"
#include "method.hpp"
#include "mol/gto_types.hpp"
#include "mol/mole_builder.hpp"
#include "nevpt2/mps_response.hpp"
#include "nevpt2/nevpt2.hpp"
#include "nevpt2/plan.hpp"
#include "scf/x2c.hpp"
#include "scf/x2chf.hpp"
#include "utils/msg.hpp"
#include "utils/parallel.hpp"
#include "wavefunction.hpp"

namespace autoqc {
static void RunMPSSpinorNevpt2Example() {
  Runtime runtime(
      RuntimeOptions{.use_mpi = std::getenv("AUTOQC_DMRG_MPI") != nullptr,
                     .topology = {.max_ranks_per_node = 4,
                                  .node_threads = 8,
                                  .node_memory_bytes = 4UZ << 30}});
  ExecutionContext context(runtime);
  constexpr auto mol_plan = Mole::Create()
                                .Atom("O", 0., 0., 0.)
                                .Atom("H", .758, 0., .504)
                                .Atom("H", -.746, .1, .514)
                                .Angstrom()
                                .Basis("sto-3g")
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
    constexpr std::array<block2::ubond_t, 4> bonds{16, 32, 32, 32};
    constexpr std::array noises{0., 0., 0., 0.};
    DMRGSolver<block2::ElemOpTypes::SGF, std::complex<double>> solver(
        local_path, mol.GetAllocator(), mol.MaxMemoryBytes(),
        {.stack_bytes = 64UZ << 20,
         .bond_dimension = 32,
         .sweeps = 12,
         .energy_tolerance = 1e-13,
         .davidson_tolerance = 1e-24,
         .bond_dimensions = bonds,
         .noises = noises,
         .two_site_only = true,
         .mps_directory = shared_path},
        &context);

    constexpr std::array active{6UZ, 7UZ, 8UZ, 9UZ, 10UZ, 11UZ};
    constexpr std::array inactive{0UZ, 1UZ, 2UZ, 3UZ, 4UZ, 5UZ};
    const DMRGSCF dmrg(hf, scf, MCSCFOrbitals{active, inactive}, solver);
    const auto cas = dmrg.Run(context, States(Root(0, 0)), MCSCFAlgorithm::kWMK,
                              {.integrals = GtoBackend::kLibcint});
    const auto ref = DMRGReference(solver, cas);
    const bool big_site = std::getenv("AUTOQC_NEVPT2_BIG_SITE") != nullptr;
    const NEVPT2Options options{
        .integral_backend = GtoBackend::kLibcint,
        .semi_internal_solver = big_site ? NEVPT2SemiInternalSolver::kBigSiteMPS
                                         : NEVPT2SemiInternalSolver::kMPS};
    const NEVPT2 correction(hf, ref);
    const auto prepared = correction.Prepare(context, options);
    const auto result = prepared.Run(context, options);
    context.Require(result.native_rank4_requests == 0,
                    ArrayErrorCode::kBackend);
    if (context.Rank() == 0) {
      msg::println("DMRG-SCF {:.12f} Eh", cas.energy);
      msg::println("Six-IC + two-MPS NEVPT2 {:.12f} Eh", result.e_total);
      for (auto c = 0UZ; c < kNEVPT2MPSClasses.size(); ++c) {
        const auto& data = result.semi_internal[c];
        msg::println("{} W={:.12f} Eh, |residual|={:.3e}",
                     ICSectorName(kNEVPT2MPSClasses[c]),
                     std::real(data.coupling.Data()[0]),
                     data.columns.Data()[0].global_residual);
      }
    }
  }

  context.Close();
  runtime.Shutdown();
}
}  // namespace autoqc

int main() try {
  const auto run = &autoqc::RunMPSSpinorNevpt2Example;
  run();
} catch (const std::exception& error) {
  autoqc::msg::ReportError(error.what());
  return 1;
} catch (...) {
  autoqc::msg::ReportError("Unexpected non-standard exception");
  return 1;
}
